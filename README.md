# Deteksi dan Klasifikasi Cacat Jalur PCB (PKU-Market-PCB)

Proyek Analisis dan Pengolahan Citra Digital (**Studi Kasus C: Deteksi Cacat Produk/Permukaan**) dengan pendekatan **pengolahan citra klasik + machine learning tabular ringan di CPU** (tanpa GPU).

## Ringkasan Pipeline
1. **Akuisisi & Analisis Awal:** Memuat 10 template PCB normal, seluruh 693 citra cacat non-rotasi (6 kelas: *missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper*) beserta anotasi XML *ground truth*, serta ~30 citra terotasi untuk uji *Image Registration*.
2. **Preprocessing:** *Resizing* proporsional skala `0.5`, konversi *grayscale* + CIELAB, *Gaussian Blur* (`3x3`), dan registrasi **ORB + RANSAC Homography** untuk citra terotasi.
3. **Metode Inti (Perbandingan 2 Metode):**
   - **Metode 1 (Baseline):** *Absolute Image Subtraction* (`|Template - Uji|`) + *Global Otsu* + Morfologi (*Opening* + *Closing*).
   - **Metode 2 (Pembanding):** *SSIM Difference Map* (`1 - SSIM`, implementasi OpenCV berbasis Wang et al., 2004) + *Otsu* + Morfologi (*Opening* + *Closing*).
4. **Ekstraksi Fitur & Klasifikasi (1 Metode Ringan):** Fitur bentuk (*area, perimeter, aspect ratio, circularity, solidity, extent*), polaritas selisih intensitas & warna CIELAB, serta konteks lokal → **Random Forest Classifier** (*Stratified Split* 80:20 & 5-Fold CV).
5. **Evaluasi & Kasus Gagal:** Precision, Recall, F1-Score, Counting Error (MAE), waktu komputasi (ms/citra), *Confusion Matrix* 6×6, *Feature Importance*, dan dokumentasi visual kasus gagal (*False Positive / False Negative*).

## Sumber Dataset
- **PKU-Market-PCB** — Huang, Weibo & Peng Wei (2019), *"A PCB dataset for defects detection and classification"*, Peking University Open Lab on Human Robot Interaction.
- Tautan resmi: [Kaggle — PCB Defects (`akhatova/pcb-defects`)](https://www.kaggle.com/datasets/akhatova/pcb-defects) | [Peking University Open Lab](https://robotics.pkusz.edu.cn/resources/datasetENG/).

## Struktur Folder
```text
pcb-defect-analysis/
├── .gitignore               # Mengecualikan data/, outputs/, dan cache dari GitHub
├── README.md                # Dokumentasi proyek dan panduan eksekusi
├── requirements.txt         # Daftar pustaka Python ringan
├── data/                    # Folder dataset lokal (otomatis via kagglehub di Colab)
├── notebooks/
│   └── main_pipeline.ipynb  # Notebook utama (Colab-ready & Lokal, Tahap 1–8)
├── src/
│   ├── dataset.py           # Loader PKU-Market-PCB, parser XML VOC, generator demo
│   ├── preprocessing.py     # Resize, grayscale, blur, ORB + Homography registration
│   ├── detection.py         # Metode 1 (Subtraction + Otsu) vs Metode 2 (SSIM Map)
│   ├── features_clf.py      # Fitur bentuk, polaritas, konteks lokal + Random Forest
│   ├── evaluation.py        # IoU/Centroid matching, Precision/Recall/F1, MAE, runtime
│   └── visualization.py     # Plot histogram, perbandingan side-by-side, CM, feature importance
├── outputs/                 # Semua grafik PNG & tabel CSV hasil otomatis tersimpan di sini
└── report/                  # Tempat menyimpan laporan PDF (6–12 halaman) dan slide video
```

## Cara Menjalankan di Google Colab (Via GitHub)
1. **Unggah proyek ini ke GitHub** dari komputer lokal:
   ```bash
   cd pcb-defect-analysis
   git init
   git add .
   git commit -m "Initial commit: PCB defect detection & classification pipeline"
   git branch -M main
   git remote add origin https://github.com/USERNAME_ANDA/pcb-defect-analysis.git
   git push -u origin main
   ```
2. **Buka di Google Colab:** Pilih **File → Open notebook → GitHub**, masukkan URL repository Anda, lalu buka `notebooks/main_pipeline.ipynb`.
3. **Edit 1 baris konfigurasi:** Pada **Sel 0 (Setup Google Colab)**, ganti `GITHUB_REPO_URL` dengan URL repository GitHub Anda.
4. **Jalankan semua sel:** Klik **Runtime → Run all**. Notebook akan otomatis melakukan `git clone`, memasang `kagglehub`, mengunduh dataset PKU-Market-PCB, menjalankan seluruh eksperimen (~2–3 menit di CPU Colab), dan mengunduh file `hasil_outputs_pcb.zip` berisi seluruh grafik serta tabel evaluasi.

## Cara Menjalankan di Komputer Lokal
1. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Ekstrak folder `PCB_DATASET/` dari Kaggle ke dalam `data/` (atau biarkan kosong untuk mencoba mode demo sintetis).
3. Jalankan `notebooks/main_pipeline.ipynb` menggunakan Jupyter Notebook atau VS Code.
