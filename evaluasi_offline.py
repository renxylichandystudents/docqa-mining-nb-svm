"""Evaluasi tanpa antarmuka (bisa dijalankan di Google Colab / terminal).
python evaluasi_offline.py contoh_dokumen/Panduan_Perawatan_Rumah.pdf contoh_dokumen/pertanyaan_uji_20.csv
"""
import sys, os, json
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import core

doc = sys.argv[1] if len(sys.argv) > 1 else "contoh_dokumen/Panduan_Perawatan_Rumah.pdf"
qcsv = sys.argv[2] if len(sys.argv) > 2 else "contoh_dokumen/pertanyaan_uji_20.csv"
out = sys.argv[3] if len(sys.argv) > 3 else "hasil_evaluasi"
os.makedirs(out, exist_ok=True)

text = core.extract_text(doc, open(doc, "rb").read())
bot = core.DocBot(core.segment(text))
res = core.evaluate(bot, pd.read_csv(qcsv))
res["tabel"].to_csv(f"{out}/hasil_per_pertanyaan.csv", index=False)
for name, cmap in [("Naive Bayes", "Blues"), ("SVM", "Oranges")]:
    core.plot_cm(res[name]["cm"], res["labels"], f"Confusion Matrix — {name}", cmap)\
        .savefig(f"{out}/cm_{name.replace(' ', '_').lower()}.png", bbox_inches="tight")
ringkas = {"dokumen": doc, "kelas": res["labels"], "jumlah_kalimat_latih": len(bot.df),
           "akurasi_naive_bayes": res["Naive Bayes"]["akurasi"], "akurasi_svm": res["SVM"]["akurasi"],
           "akurasi_jawaban_chatbot": res["akurasi_jawaban"],
           "cv": {k: float(v) for k, v in res["cv"].items()},
           "confusion_matrix": {n: res[n]["cm"].tolist() for n in ["Naive Bayes", "SVM"]},
           "report": {n: res[n]["report"] for n in ["Naive Bayes", "SVM"]}}
json.dump(ringkas, open(f"{out}/ringkasan.json", "w"), indent=2, default=float)
print(json.dumps({k: ringkas[k] for k in ["akurasi_naive_bayes", "akurasi_svm", "akurasi_jawaban_chatbot", "cv"]}, indent=2))
