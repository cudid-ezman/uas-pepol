# UAS Pengenalan Pola — Kelompok <NN>

Klasifikasi kualitas air sungai (*Baik*, *Sedang*, *Buruk*) menggunakan dataset **Indian Water Quality Data** (`water_dataX.csv`).

- **Mata Kuliah:** Pengenalan Pola (PIF251421), Semester 5, TA 2026/2027
- **Dosen Pengampu:** Liza Afriyanti, M.Kom
- **Program Studi:** Teknik Informatika, UIN Sultan Syarif Kasim Riau

## Anggota Kelompok
| No | Nama | NIM | Peran |
|----|------|-----|-------|
| 1 | Ahmad Hadid | <NIM> | <Peran> |
| 2 | <Nama Anggota 2> | <NIM> | <Peran> |
| 3 | <Nama Anggota 3> | <NIM> | <Peran> |

## Dataset
- **Nama:** Indian Water Quality Data (`water_dataX.csv`)
- **Tautan Sumber:** <URL Kaggle / sumber resmi>
- **Pembuat & Tahun:** <Nama pembuat, tahun>
- **Lisensi:** <Contoh: CC0 / CC BY 4.0 / ketentuan repositori>
- **Cara Mendapatkan:** Unduh `water_dataX.csv` dari tautan di atas dan letakkan di `data/water_dataX.csv` (jika belum tersedia di repositori).

## Struktur Folder
```text
uas-pepol/
├── config.yaml
├── requirements.txt
├── data/
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   ├── models.py
│   ├── evaluate.py
│   └── plots.py
├── notebooks/
│   ├── 01_telaah_eda.ipynb
│   ├── 02_praproses_fitur.ipynb
│   ├── 03_pemodelan.ipynb
│   └── 04_evaluasi_tradeoff.ipynb
├── results/
│   ├── metrics_cv.csv
│   ├── summary.csv
│   ├── figures/
│   └── best_model.joblib
└── laporan/
```

## Instalasi & Menjalankan
1. Clone repositori:
   ```bash
   git clone [https://github.com/cudid-ezman/uas-pepol.git](https://github.com/cudid-ezman/uas-pepol.git)
   cd uas-pepol
   ```
2. Buat virtual environment dan pasang dependensi (Python >= 3.10):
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

Seluruh metrik CV, ringkasan hasil, grafik PNG (>= 150 dpi), dan model terbaik otomatis tersimpan di folder `results/`.

## Alur Kerja Git (Kolaborasi Tim)
Sebelum mulai mengedit, selalu tarik perubahan terbaru:
```bash
git pull origin main
```
Setelah selesai mengedit dan menyimpan file:
```bash
git add .
git commit -m "feat: deskripsi singkat perubahan"
git push origin main
```
