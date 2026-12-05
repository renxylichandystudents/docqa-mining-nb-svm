# DocQA Mining — Chatbot Tanya-Jawab Dokumen + Evaluasi Naive Bayes & SVM

Tugas Data Mining (01MKMM002) — Dosen: Dr. Ir. Agung Budi Susanto

| NIM | Nama |
|---|---|
| 261012000048 | Rangga Rakhazona Pamungkas |
| 261012000110 | Renxy Lichandy |
| 261012000117 | Rosihan Anwar |
| 261012000093 | Tajul Tabrizi |
| 261012000078 | Irwan Abdullah |

## Isi folder
```
app.py                 # aplikasi Streamlit (3 tab: Chatbot, Dokumen, Evaluasi)
core.py                # ekstraksi PDF/DOCX/TXT, segmentasi, TF-IDF, Naive Bayes, SVM, evaluasi
evaluasi_offline.py    # evaluasi tanpa UI (terminal / Google Colab), simpan confusion matrix PNG
requirements.txt
contoh_dokumen/
  Panduan_Perawatan_Rumah.pdf / .docx / .txt   # dokumen referensi kelompok
  pertanyaan_uji_20.csv                        # 20 pertanyaan uji + label + jawaban acuan
```

## A. Jalankan lokal (laptop)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Buka http://localhost:8501

## B. Jalankan online (Streamlit Community Cloud)
1. Upload seluruh isi folder ini ke repository GitHub (public).
2. Buka https://share.streamlit.io → **Create app** → pilih repo, branch `main`, file `app.py` → **Deploy**.
3. Bagikan URL `*.streamlit.app` saat presentasi.

## C. Evaluasi via terminal / Colab
```bash
python evaluasi_offline.py contoh_dokumen/Panduan_Perawatan_Rumah.pdf contoh_dokumen/pertanyaan_uji_20.csv hasil_evaluasi
```

## Format CSV pertanyaan uji
| pertanyaan | label | jawaban_acuan |
|---|---|---|
| Apa fungsi MCB di rumah? | Listrik | Memutus aliran listrik otomatis saat beban berlebih |

`label` boleh nama bagian (dicocokkan otomatis ke judul BAB) atau nomor bagian (1, 2, …).

## Alur demo (saran)
1. Sidebar → pilih/upload dokumen. Tab **Dokumen** menunjukkan pembagian BAB = kelas.
2. Tab **Chatbot** → tanya 3–4 pertanyaan + 1 pertanyaan di luar dokumen (bot menjawab "tidak ditemukan").
3. Tab **Evaluasi** → *Jalankan Evaluasi* → tunjukkan akurasi NB vs SVM dan dua confusion matrix.
4. Jika dosen memberi dokumen baru: upload → Evaluasi → *Draf otomatis dari dokumen* → edit → jalankan.
