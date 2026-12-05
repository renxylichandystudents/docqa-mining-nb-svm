"""
core.py — Mesin chatbot dokumen + klasifikasi Naive Bayes & SVM.
Dipakai oleh app.py (Streamlit) dan evaluasi_offline.py.
"""
import io, re, difflib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------- stopword
STOPWORDS = set("""
yang dan di ke dari untuk pada dengan atau ini itu adalah ada akan juga tidak bisa dapat agar karena
sebagai oleh dalam saat jika maka lalu harus sudah lebih sangat seperti hingga sampai antara setelah
sebelum apa apakah bagaimana berapa kapan kenapa mengapa siapa mana dimana saya kami kita anda kamu
nya pun tersebut secara umumnya umum sebaiknya biasanya perlu yaitu bahwa para tiap setiap serta
cara membuat buat hari sering supaya terus jenis saja tolong mohon halo hai terima kasih
""".split())

def clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9,\s]", " ", text)
    tokens = [t for t in text.split() if t not in STOPWORDS]
    return " ".join(tokens)

# ---------------------------------------------------------------- ekstraksi
def extract_text(name: str, data: bytes) -> str:
    name = name.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    if name.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in d.paragraphs)
    return data.decode("utf-8", errors="ignore")

HEADING_RE = re.compile(r"^\s*((BAB|Bab|CHAPTER|Chapter|BAGIAN|Bagian)\s+[\dIVXivx]+\b.*|\d{1,2}\.\s+[A-Z][^.]{2,80})$")

def split_sentences(text: str):
    text = re.sub(r"\s+", " ", text)
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [s.strip() for s in sents if len(s.split()) >= 4]

def short_label(heading: str) -> str:
    h = re.sub(r"^\s*(BAB|Bab|CHAPTER|Chapter|BAGIAN|Bagian)\s+[\dIVXivx]+\s*[:.\-]?\s*", "", heading)
    h = re.sub(r"^\d{1,2}\.\s*", "", h)
    return h.strip().title()[:40] or heading.strip()[:40]

def segment(text: str, n_fallback: int = 5):
    """Bagi dokumen menjadi bagian (kelas). Pakai judul BAB/Bagian bila ada,
    jika tidak ada, bagi rata menjadi n_fallback bagian."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    sections, cur_h, buf = [], None, []
    for l in lines:
        if HEADING_RE.match(l):
            if cur_h and buf:
                sections.append((cur_h, " ".join(buf)))
            cur_h, buf = l, []
        elif cur_h:
            buf.append(l)
    if cur_h and buf:
        sections.append((cur_h, " ".join(buf)))
    if len(sections) >= 2:
        return [(short_label(h), split_sentences(b)) for h, b in sections]
    sents = split_sentences(" ".join(lines))
    chunks = np.array_split(np.arange(len(sents)), max(2, n_fallback))
    return [(f"Bagian {i+1}", [sents[j] for j in c]) for i, c in enumerate(chunks) if len(c)]

# ---------------------------------------------------------------- model
def _features():
    return make_union(
        TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(preprocessor=clean, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
    )

class DocBot:
    def __init__(self, sections):
        self.sections = sections
        self.labels = [s[0] for s in sections]
        rows = [(sent, lab) for lab, sents in sections for sent in sents]
        self.df = pd.DataFrame(rows, columns=["kalimat", "label"])
        X, y = self.df["kalimat"].tolist(), self.df["label"].tolist()
        self.nb = make_pipeline(_features(), MultinomialNB(alpha=0.1)).fit(X, y)
        self.svm = make_pipeline(_features(), LinearSVC(C=1.0)).fit(X, y)
        self.retr = TfidfVectorizer(preprocessor=clean, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.S = self.retr.fit_transform(X)
        self.words = [{_stem(w) for w in clean(x).replace(",", " ").split()} for x in X]

    def answer(self, q: str, top_k: int = 2):
        """Jawab pertanyaan: prediksi bagian dengan SVM, lalu ambil kalimat paling relevan."""
        sec = self.svm.predict([q])[0]
        sims = cosine_similarity(self.retr.transform([q]), self.S).ravel()
        qw = {_stem(w) for w in clean(q).replace(",", " ").split() if len(w) > 2}
        overlap = np.array([len(qw & w) for w in self.words])
        boost = np.where(self.df["label"].values == sec, 0.05, 0.0) + 0.05 * overlap
        idx = np.argsort(-(sims + boost))[:top_k]
        best = sims[idx[0]]
        if best < 0.08 or overlap.max() == 0:
            return "Maaf, informasi tersebut tidak ditemukan di dokumen.", sec, float(best), []
        keep = [i for i in idx if sims[i] >= best * 0.6]
        # kalimat pendek dilengkapi kalimat lanjutannya (konteks paragraf yang sama)
        top = keep[0]
        if len(self.df["kalimat"].iloc[top].split()) < 15 and top + 1 < len(self.df) \
                and self.df["label"].iloc[top + 1] == self.df["label"].iloc[top] and top + 1 not in keep:
            keep.insert(1, top + 1)
        sents = [self.df["kalimat"].iloc[i] for i in keep[:3]]
        return " ".join(sents), sec, float(best), [self.df["label"].iloc[i] for i in keep[:3]]

# ---------------------------------------------------------------- evaluasi
def map_labels(test_labels, doc_labels):
    """Cocokkan label di CSV uji ke nama bagian dokumen (nomor atau kemiripan teks)."""
    mapping = {}
    for t in sorted(set(map(str, test_labels))):
        if t.strip().isdigit() and 1 <= int(t) <= len(doc_labels):
            mapping[t] = doc_labels[int(t) - 1]; continue
        tl = clean(t.replace("&", " "))
        scores = [difflib.SequenceMatcher(None, tl, clean(d)).ratio()
                  + 0.5 * len(set(tl.split()) & set(clean(d).split())) for d in doc_labels]
        mapping[t] = doc_labels[int(np.argmax(scores))]
    return mapping

def _stem(w):  # stemming sederhana: buang awalan/akhiran umum bahasa Indonesia
    w = re.sub(r"^(meng|meny|mem|men|me|peng|pem|pen|pe|ber|ter|di|ke|se)", "", w) if len(w) > 5 else w
    w = re.sub(r"(kan|an|nya|lah|i)$", "", w) if len(w) > 5 else w
    return w

def answer_similarity(answer: str, reference: str) -> float:
    """Kesesuaian jawaban = proporsi kata kunci jawaban acuan yang muncul di jawaban chatbot."""
    ref = {_stem(w) for w in clean(reference).replace(",", " ").split() if len(w) > 1}
    ans = {_stem(w) for w in clean(answer).replace(",", " ").split()}
    return len(ref & ans) / len(ref) if ref else 0.0

def evaluate(bot: DocBot, test: pd.DataFrame, sim_threshold: float = 0.50):
    mapping = map_labels(test["label"], bot.labels)
    y_true = test["label"].astype(str).map(mapping).tolist()
    qs = test["pertanyaan"].tolist()
    p_nb, p_svm = bot.nb.predict(qs), bot.svm.predict(qs)
    rows = []
    for i, q in enumerate(qs):
        ans, sec, score, _ = bot.answer(q)
        ref = str(test["jawaban_acuan"].iloc[i]) if "jawaban_acuan" in test else ""
        sim = answer_similarity(ans, ref) if ref else np.nan
        rows.append({"No": i + 1, "Pertanyaan": q, "Label Asli": y_true[i],
                     "Prediksi NB": p_nb[i], "Prediksi SVM": p_svm[i],
                     "NB Benar": p_nb[i] == y_true[i], "SVM Benar": p_svm[i] == y_true[i],
                     "Jawaban Chatbot": ans, "Jawaban Acuan": ref,
                     "Kemiripan": round(sim, 3), "Jawaban Sesuai": bool(sim >= sim_threshold) if ref else None})
    res = pd.DataFrame(rows)
    labels = bot.labels
    out = {"tabel": res, "mapping": mapping, "labels": labels}
    for name, pred in [("Naive Bayes", p_nb), ("SVM", p_svm)]:
        out[name] = {
            "akurasi": accuracy_score(y_true, pred),
            "cm": confusion_matrix(y_true, pred, labels=labels),
            "report": classification_report(y_true, pred, labels=labels, output_dict=True, zero_division=0),
        }
    out["akurasi_jawaban"] = res["Jawaban Sesuai"].mean() if "jawaban_acuan" in test else None
    # validasi silang 5-fold pada kalimat dokumen (pembanding tambahan NB vs SVM)
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    X, y = bot.df["kalimat"].tolist(), bot.df["label"].tolist()
    k = max(2, min(5, bot.df["label"].value_counts().min()))
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    out["cv"] = {
        "k": k,
        "Naive Bayes": cross_val_score(make_pipeline(_features(), MultinomialNB(alpha=0.1)), X, y, cv=cv).mean(),
        "SVM": cross_val_score(make_pipeline(_features(), LinearSVC(C=1.0)), X, y, cv=cv).mean(),
    }
    return out

def plot_cm(cm, labels, title, cmap="Blues"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    im = ax.imshow(cm, cmap=cmap)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    thr = cm.max() / 2 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > thr else "black")
    ax.set_xlabel("Label Prediksi"); ax.set_ylabel("Label Aktual"); ax.set_title(title, fontsize=11, weight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig
