"""
DocQA Mining — Chatbot Tanya-Jawab Dokumen (PDF/DOCX/TXT)
+ Uji kesesuaian pertanyaan-jawaban dengan Naive Bayes & SVM (Confusion Matrix)

Tugas Data Mining 01MKMM002 — Dosen: Dr. Ir. Agung Budi Susanto
Jalankan:  streamlit run app.py
"""
import os, io
import numpy as np
import pandas as pd
import streamlit as st
import core

BASE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE, "contoh_dokumen")
ANGGOTA = [
    ("261012000048", "Rangga Rakhazona Pamungkas"),
    ("261012000110", "Renxy Lichandy"),
    ("261012000117", "Rosihan Anwar"),
    ("261012000093", "Tajul Tabrizi"),
    ("261012000078", "Irwan Abdullah"),
]

st.set_page_config(page_title="DocQA Mining — NB vs SVM", page_icon="📄", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.hero {background: linear-gradient(120deg,#0b3d91,#1565c0); color:#fff; padding:18px 22px; border-radius:14px; margin-bottom:12px}
.hero h1 {font-size:1.55rem; margin:0} .hero p {margin:4px 0 0 0; opacity:.9}
.src {font-size:.8rem; color:#5f6b7a}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>📄 DocQA Mining — Chatbot Tanya-Jawab Dokumen</h1>'
            '<p>Upload dokumen PDF/DOCX/TXT → tanya apa saja → uji akurasi dengan Naive Bayes &amp; SVM</p></div>',
            unsafe_allow_html=True)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("1. Dokumen Referensi")
    up = st.file_uploader("Upload dokumen (PDF / DOCX / TXT)", type=["pdf", "docx", "txt"])
    samples = sorted(f for f in os.listdir(SAMPLE_DIR) if f.lower().endswith((".pdf", ".docx", ".txt")))
    pick = st.selectbox("…atau pakai dokumen contoh kelompok", samples) if not up else None
    n_fb = st.slider("Jumlah bagian jika dokumen tanpa judul BAB", 2, 10, 5,
                     help="Dokumen dibagi per BAB/Bagian. Jika tidak ada judul, dibagi rata.")
    st.divider()
    st.caption("**Mata Kuliah:** Data Mining (01MKMM002)  \n**Dosen:** Dr. Ir. Agung Budi Susanto")
    st.caption("**Anggota Kelompok:**  \n" + "  \n".join(f"{n} — {m}" for n, m in ANGGOTA))

if up:
    doc_name, doc_bytes = up.name, up.getvalue()
else:
    doc_name = pick
    with open(os.path.join(SAMPLE_DIR, pick), "rb") as f:
        doc_bytes = f.read()

@st.cache_resource(show_spinner="Membaca dokumen & melatih Naive Bayes + SVM…")
def build(name, data, n):
    text = core.extract_text(name, data)
    return text, core.DocBot(core.segment(text, n))

try:
    text, bot = build(doc_name, doc_bytes, n_fb)
except Exception as e:
    st.error(f"Dokumen gagal diproses: {e}")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Dokumen", doc_name if len(doc_name) < 28 else doc_name[:25] + "…")
c2.metric("Jumlah kata", f"{len(text.split()):,}".replace(",", "."))
c3.metric("Bagian (kelas)", len(bot.labels))
c4.metric("Kalimat data latih", len(bot.df))

tab_chat, tab_doc, tab_eval = st.tabs(["💬 Chatbot", "📚 Dokumen & Data Latih", "📊 Evaluasi NB vs SVM"])

# ------------------------------------------------------------------ chatbot
with tab_chat:
    st.caption("Jawaban diambil langsung dari isi dokumen (extractive QA). "
               "Bagian dokumen diprediksi oleh SVM, kalimat jawaban dipilih dengan TF-IDF + cosine similarity.")
    key = f"chat_{doc_name}"
    st.session_state.setdefault(key, [])
    for m in st.session_state[key]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("meta"):
                st.markdown(f'<div class="src">{m["meta"]}</div>', unsafe_allow_html=True)
    q = st.chat_input("Tanyakan sesuatu tentang isi dokumen…")
    if q:
        st.session_state[key].append({"role": "user", "content": q})
        ans, sec, score, _ = bot.answer(q)
        nb_sec = bot.nb.predict([q])[0]
        meta = (f"📌 Bagian (SVM): <b>{sec}</b> · Bagian (Naive Bayes): <b>{nb_sec}</b> · "
                f"skor kemiripan: {score:.2f}")
        st.session_state[key].append({"role": "assistant", "content": ans, "meta": meta})
        st.rerun()
    if st.session_state[key] and st.button("🧹 Bersihkan percakapan"):
        st.session_state[key] = []
        st.rerun()

# ------------------------------------------------------------------ dokumen
with tab_doc:
    st.subheader("Pembagian dokumen menjadi kelas")
    cnt = bot.df["label"].value_counts().reindex(bot.labels)
    st.bar_chart(cnt.rename("Jumlah kalimat"))
    for lab, sents in bot.sections:
        with st.expander(f"{lab} — {len(sents)} kalimat"):
            for s in sents:
                st.write("• " + s)
    with st.expander("Teks mentah hasil ekstraksi"):
        st.text(text[:20000])

# ------------------------------------------------------------------ evaluasi
def auto_questions(bot, n=20, seed=7):
    """Draf pertanyaan otomatis: kata kunci kalimat terpilih -> pertanyaan; kalimat -> jawaban acuan."""
    rng = np.random.default_rng(seed)
    per = max(1, n // len(bot.labels))
    rows = []
    for lab in bot.labels:
        sub = bot.df[bot.df["label"] == lab]
        for i in rng.choice(len(sub), size=min(per, len(sub)), replace=False):
            s = sub["kalimat"].iloc[i]
            words = [w for w in core.clean(s).replace(",", " ").split() if len(w) > 3][:5]
            rows.append({"pertanyaan": "Jelaskan tentang " + " ".join(words) + "?", "label": lab, "jawaban_acuan": s})
    df = pd.DataFrame(rows).head(n)
    df.insert(0, "no", range(1, len(df) + 1))
    return df

with tab_eval:
    st.subheader("Uji kesesuaian pertanyaan dengan jawaban")
    st.caption("Setiap pertanyaan uji diberi **label bagian dokumen** yang benar. Naive Bayes dan SVM "
               "(dilatih dari kalimat dokumen) memprediksi bagian untuk tiap pertanyaan → akurasi & confusion matrix. "
               "Jawaban chatbot juga dibandingkan dengan jawaban acuan.")
    src = st.radio("Sumber pertanyaan uji", ["Contoh 20 pertanyaan kelompok", "Upload CSV", "Draf otomatis dari dokumen"],
                   horizontal=True)
    default_csv = os.path.join(SAMPLE_DIR, "pertanyaan_uji_20.csv")
    if src == "Upload CSV":
        f = st.file_uploader("CSV berkolom: pertanyaan, label, jawaban_acuan", type=["csv"], key="csvq")
        test = pd.read_csv(f) if f else None
    elif src == "Draf otomatis dari dokumen":
        test = auto_questions(bot)
        st.info("Draf otomatis — sebaiknya edit kalimat pertanyaan agar lebih alami sebelum dievaluasi.")
    else:
        test = pd.read_csv(default_csv)
    if test is not None:
        test = st.data_editor(test, num_rows="dynamic", use_container_width=True, key=f"ed_{src}_{doc_name}",
                              column_config={"label": st.column_config.TextColumn(
                                  help="Nama bagian/BAB atau nomor bagian (1, 2, …)")})
        thr = st.slider("Ambang kesesuaian jawaban (proporsi kata kunci jawaban acuan)", 0.1, 0.9, 0.5, 0.05)
        if st.button("▶️ Jalankan Evaluasi", type="primary"):
            test = test.dropna(subset=["pertanyaan", "label"])
            res = core.evaluate(bot, test, thr)
            st.session_state[f"res_{doc_name}"] = res
        res = st.session_state.get(f"res_{doc_name}")
        if res:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Akurasi Naive Bayes", f"{res['Naive Bayes']['akurasi']*100:.1f}%")
            m2.metric("Akurasi SVM", f"{res['SVM']['akurasi']*100:.1f}%")
            if res["akurasi_jawaban"] is not None:
                m3.metric("Jawaban chatbot sesuai", f"{res['akurasi_jawaban']*100:.1f}%")
            m4.metric(f"CV {res['cv']['k']}-fold (NB / SVM)",
                      f"{res['cv']['Naive Bayes']*100:.0f}% / {res['cv']['SVM']*100:.0f}%")
            with st.expander("Pemetaan label CSV → bagian dokumen"):
                st.json(res["mapping"])
            g1, g2 = st.columns(2)
            g1.pyplot(core.plot_cm(res["Naive Bayes"]["cm"], res["labels"], "Confusion Matrix — Naive Bayes", "Blues"))
            g2.pyplot(core.plot_cm(res["SVM"]["cm"], res["labels"], "Confusion Matrix — SVM", "Oranges"))
            st.markdown("**Precision / Recall / F1 per kelas**")
            r1, r2 = st.columns(2)
            for col, name in [(r1, "Naive Bayes"), (r2, "SVM")]:
                rep = pd.DataFrame(res[name]["report"]).T.round(3)
                col.caption(name); col.dataframe(rep, use_container_width=True)
            st.markdown("**Detail hasil per pertanyaan**")
            st.dataframe(res["tabel"], use_container_width=True, hide_index=True)
            st.download_button("⬇️ Unduh hasil evaluasi (CSV)", res["tabel"].to_csv(index=False).encode("utf-8"),
                               "hasil_evaluasi.csv", "text/csv")
