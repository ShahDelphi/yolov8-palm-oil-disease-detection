# 🌴 Deteksi & Perhitungan Severity Bercak Daun Kelapa Sawit

[![Python Version](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![YOLOv8](https://img.shields.io/badge/Model-YOLOv8--Segment-green?logo=ultralytics&logoColor=white)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/Computer%20Vision-OpenCV-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)

Aplikasi berbasis web untuk mendeteksi penyakit **Bercak Daun (Leaf Spot)** pada kelapa sawit secara otomatis, menghitung luas area kerusakan daun, serta mengukur tingkat keparahan (severity) infeksi menggunakan model Deep Learning **YOLOv8 Segmentation** dan framework **Streamlit**.

Proyek ini dikembangkan sebagai bagian dari **Tugas Akhir / Portofolio** untuk memberikan solusi kecerdasan buatan (AI) di bidang pertanian presisi (*precision agriculture*), khususnya dalam pemantauan kesehatan tanaman kelapa sawit.

---

## ✨ Fitur Utama

- **Deteksi & Segmentasi Presisi**: Menggunakan model YOLOv8-segment (`best_v15.pt`) untuk mendeteksi area `Bercak_Daun` (Leaf Spot) dan `Daun_Utuh` (Healthy Leaf) dalam bentuk mask pixel-level.
- **Perhitungan Luas Piksel Otomatis**: Menghitung jumlah piksel terinfeksi dan piksel daun sehat untuk penaksiran area secara kuantitatif.
- **Kalkulasi Severity Index**: Menghitung persentase tingkat keparahan penyakit pada helaian daun secara real-time.
- **Kategorisasi Standar**: Mengklasifikasikan tingkat keparahan ke dalam 5 kategori standar berdasarkan metode ilmiah **Cameron et al., 2024**.
- **Validasi Spesies Daun**: Sistem secara otomatis mendeteksi jika objek yang diunggah bukan daun kelapa sawit (`Daun_Non_Sawit`) dan memberikan peringatan visual kepada pengguna.
- **UI/UX Interaktif & Compact**: Antarmuka web yang bersih, responsif, dan mudah digunakan dengan metrik visualisasi yang informatif.

---

## ⚙️ Logika Pemrosesan & Alur Kode

Aplikasi ini bekerja dengan mengintegrasikan hasil prediksi model Deep Learning YOLOv8-segment ke dalam logika pemrograman Python menggunakan pustaka NumPy dan OpenCV:

1. **Inference Model (YOLOv8)**:
   Model mendeteksi objek daun dan bercak pada gambar. Hasil prediksi berupa bounding boxes beserta *segmentation masks* untuk setiap objek yang terdeteksi.

2. **Ekstraksi & Binarisasi Mask (NumPy)**:
   Piksel pada *segmentation mask* diubah menjadi representasi array biner (0 untuk latar belakang, 1 untuk objek daun/bercak). Batas threshold yang digunakan adalah `0.5`:
   ```python
   mask_binary = (mask > 0.5).astype(np.uint8)
   ```

3. **Perhitungan Luas Area Piksel**:
   Luas area dihitung dengan menjumlahkan seluruh piksel bernilai `1` pada array biner mask yang telah disesuaikan ukurannya ke dimensi gambar asli:
   ```python
   area = np.sum(mask_binary > 0)
   ```

4. **Kalkulasi Persentase Infeksi (Severity)**:
   Persentase tingkat keparahan dihitung dari rasio total piksel area bercak terhadap total piksel daun keseluruhan (bercak + daun utuh).

5. **Pemetaan Kategori (Cameron et al., 2024)**:
   Nilai tingkat keparahan tersebut dipetakan menggunakan modul pengkondisian `if-elif` ke dalam kelas klasifikasi keparahan (Tidak Terserang, Ringan, Sedang, Berat, Sangat Berat) untuk menentukan skor keparahan tanaman.

---

## 📁 Struktur Kode Program

```bash
├── app.py                     # Script utama Streamlit untuk UI dan alur aplikasi
├── severity_calculator.py     # Modul perhitungan luas piksel mask dan severity index
├── severity_categorization.py # Modul klasifikasi tingkat keparahan dan skor
├── best_v15.pt                # File bobot model YOLOv8-segment yang telah dilatih
├── requirements.txt           # Daftar dependensi pustaka Python
└── README.md                  # Dokumentasi proyek
```

---

## 🚀 Panduan Instalasi & Penggunaan

### Prerequisites
Pastikan Anda sudah menginstal **Python 3.9** atau versi yang lebih baru di sistem Anda.

### 1. Klon Repositori
```bash
git clone https://github.com/username-anda/nama-repo.git
cd nama-repo
```

### 2. Buat & Aktifkan Virtual Environment (Direkomendasikan)
- **Windows:**
  ```bash
  python -m venv venv
  venv\Scripts\activate
  ```
- **macOS/Linux:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### 3. Instal Dependensi
Instal seluruh pustaka yang diperlukan dengan menjalankan perintah berikut:
```bash
pip install -r requirements.txt
```

### 4. Jalankan Aplikasi Streamlit
Jalankan server aplikasi lokal:
```bash
streamlit run app.py
```
Aplikasi akan secara otomatis terbuka di peramban (browser) Anda pada alamat `http://localhost:8501`.

---

## 🛠️ Teknologi & Pustaka Utama

- **[Python](https://www.python.org/)** - Bahasa pemrograman utama.
- **[Streamlit](https://streamlit.io/)** - Pembuatan antarmuka web aplikasi secara cepat dan interaktif.
- **[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)** - Framework Deep Learning untuk deteksi objek dan segmentasi citra.
- **[PyTorch](https://pytorch.org/)** - Backend komputasi tensor untuk model Deep Learning.
- **[OpenCV (Open Source Computer Vision Library)](https://opencv.org/)** - Pemrosesan citra digital (operasi resize dan blending mask).
- **[NumPy](https://numpy.org/)** - Operasi manipulasi array biner mask secara efisien.
- **[Matplotlib](https://matplotlib.org/)** - Opsional untuk kebutuhan visualisasi grafik.

---

## ✍️ Kontributor & Lisensi

- **Nama Anda** - *Inisiator & Pengembang Utama* - [@username-github-anda](https://github.com/username-github-anda)
- Lisensi: Proyek ini dilisensikan di bawah **MIT License**. Lihat file LICENSE untuk detail lebih lanjut.
