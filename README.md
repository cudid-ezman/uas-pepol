# UAS Pengenalan Pola — Kelompok 5

Klasifikasi kualitas air sungai (*Baik*, *Sedang*, *Buruk*) menggunakan dataset **Indian Water Quality Data** (`water_dataX.csv`) dengan pemodelan Gaussian Naive Bayes, k-Nearest Neighbors (Euclidean), dan Support Vector Machine (linear & RBF) serta pengembangan penanganan ketidakseimbangan kelas (P2).

- **Mata Kuliah:** Pengenalan Pola (PIF251421), Semester 5, TA 2026/2027
- **Dosen Pengampu:** Liza Afriyanti, M.Kom
- **Program Studi:** Teknik Informatika, UIN Sultan Syarif Kasim Riau

## Anggota Kelompok
| No | Nama | NIM | Peran |
|----|------|-----|-------|
| 1 | M. Radika Saputra | 12450110753 | Evaluasi Holdout, Trade-off & Analisis Kesalahan; Laporan (Bab 4–5); Slide Hasil & QA |
| 2 | Ahmad Hadid | 12450110490 | Pemodelan, Tuning (k-NN & SVM) & P2; Laporan (Bab 3); Slide Model & Demo |
| 3 | Bayu Hendrawan | 12450110367 | Data, EDA, Pra-pemrosesan & PCA; Laporan (Bab 1–2); Slide Data & EDA |

*Pembagian tugas dibuat merata di ketiga aspek (kode, laporan, dan slide) dengan cross-review seluruh anggota.*

## Dataset
- **Nama:** Indian Water Quality Data (`water_dataX.csv`)
- **Tautan Sumber:** https://www.kaggle.com/datasets/anbarivan/indian-water-quality-data
- **Pembuat & Tahun:** Anbarivan N. L. (Kaggle); data pemantauan kualitas air sungai India tahun 2005–2014
- **Lisensi:** Anbarivan N. L. (sesuai arahan dosen pengampu)
- **Cara Mendapatkan:** Unduh `water_dataX.csv` dari tautan di atas dan letakkan di `data/water_dataX.csv` (jika belum tersedia di repositori).

## Struktur Folder
```text
uas-pepol/
├── config.yaml                  # seed, path data/hasil, parameter CV, grid model, P2
├── requirements.txt             # versi dependensi Python
├── data/
│   └── water_dataX.csv
├── src/
│   ├── __init__.py
│   ├── data.py                  # pemuatan, pembersihan, split stratified 80/20
│   ├── features.py              # Pipeline imputasi median, log1p, StandardScaler, PCA
│   ├── models.py                # pipeline Dummy, GNB, k-NN, SVM, grid & P2
│   ├── evaluate.py              # Stratified/Group CV, GridSearchCV, holdout, error analysis
│   └── plots.py                 # utilitas grafik PNG (>= 150 dpi)
├── notebooks/
│   ├── 01_telaah_eda.ipynb      # T1: kualitas data, EDA, risiko leakage, audit 'NAN'
│   ├── 02_praproses_fitur.ipynb # T2: log1p + scaling, perbandingan PCA vs 6 fitur penuh
│   ├── 03_pemodelan.ipynb       # T3, T4, P2: tuning k-NN & SVM, CV utama, imbalance P2
│   └── 04_evaluasi_tradeoff.ipynb # T5, T6: holdout, ROC/PR, trade-off, kesalahan, demo
├── results/
│   ├── metrics_cv.csv           # metrik per fold model utama
│   ├── summary.csv              # rata-rata ± std model utama
│   ├── metrics_cv_p2.csv        # metrik per fold eksperimen P2
│   ├── summary_p2.csv           # rata-rata ± std eksperimen P2
│   ├── pca_comparison_cv.csv    # hasil perbandingan Tanpa reduksi vs PCA
│   ├── tuned_knn_cv.csv         # hasil GridSearchCV k-NN (k=3, 5, 7)
│   ├── tuned_svm_cv.csv         # hasil GridSearchCV SVM (linear & RBF)
│   ├── tradeoff_table.csv       # tabel trade-off skor, fitur, dan waktu
│   ├── holdout_metrics.json     # metrik akhir data uji terkunci (sekali pakai)
│   ├── misclassified_test.csv   # seluruh sampel uji yang salah diprediksi
│   ├── generalization.csv       # analisis tambahan GroupKFold & split temporal
│   ├── best_model_meta.json     # metadata model terbaik
│   ├── best_model.joblib        # pipeline model terbaik
│   └── figures/                 # seluruh grafik PNG (>= 150 dpi)
└── laporan/
```

## Instalasi & Menjalankan
1. Clone repositori:
   ```bash
   git clone https://github.com/cudid-ezman/uas-pepol.git
   cd uas-pepol
   ```
2. Buat virtual environment dan pasang dependensi (Python >= 3.12):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Pastikan file `data/water_dataX.csv` sudah ada.
4. Jalankan notebook secara berurutan dengan **Restart & Run All**:
   1. `notebooks/01_telaah_eda.ipynb`
   2. `notebooks/02_praproses_fitur.ipynb`
   3. `notebooks/03_pemodelan.ipynb`
   4. `notebooks/04_evaluasi_tradeoff.ipynb`
5. Buka terminal dan jalan kan perintah ini untuk menjalankan notebooks ipynbnya :
```bash
   source .venv/bin/activate
   for nb in notebooks/0*.ipynb; do
      jupyter nbconvert --to notebook --execute --inplace "$nb" || break
   done
git status
```
Seluruh metrik CV, ringkasan hasil, grafik PNG (>= 150 dpi), dan model terbaik otomatis tersimpan di folder `results/`.

## Alur Kerja Git (Kolaborasi Tim)
Kerjakan perubahan di branch masing-masing, lalu gabungkan ke `main` lewat Pull Request setelah disepakati tim:
```bash
git checkout -b nama-branch
git add <file-yang-diubah>
git commit -m "feat: deskripsi singkat perubahan"
git push -u origin nama-branch
```
