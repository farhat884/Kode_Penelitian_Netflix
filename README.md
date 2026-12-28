# Analisis sentimen ulasan Netflix

Data: "Netflix Reviews [DAILY UPDATED]" (Kaggle), diunduh 26 April 2026.
SHA-256 netflix_reviews.csv: 3d0118280d09966a37374cfe4797aabaf98fefdd26d9daa32f318674ab91028a
Berkas data tidak disertakan. Letakkan di data/netflix_reviews.csv.

## Menjalankan (Python 3.13)

    pip install -r requirements.txt
    python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt_tab')"
    python 1_prapemrosesan.py
    python 2_model.py      # sekitar 40 menit pada 2 core
    python 3_analisis.py
    python 4_validasi_manual.py   # dapat dijalankan langsung dari prediksi.csv.gz
    python 5_kepekaan.py   # benih acak, ulasan pendek, batas grid C; perlu pred.pkl dan res.json dari 2_model.py

prediksi.csv.gz memuat reviewId, label dari skor, dan prediksi tiap model.
userName dan teks ulasan tidak disertakan.

prediksi.csv.gz diturunkan dari himpunan data berlisensi CC BY-NC-SA 4.0 (Ashish Kumar, Kaggle) dan dibagikan dengan lisensi yang sama.

label_manual_penilai1.csv dan label_manual_penilai2.csv memuat label dua penilai manusia untuk 500 ulasan yang sama (reviewId dan label saja). Kesesuaian dengan skor, TextBlob, dan model dihitung terhadap masing-masing penilai. Uji ablasi negasi (kolom *_noneg) memakai teks bersih yang sama dengan hanya menghapus kata negasi.
