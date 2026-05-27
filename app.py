import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import tempfile
import torch

# Import modul perhitungan severity
from severity_calculator import calculate_pixel_areas_and_severity
from severity_categorization import categorize_severity
# from show_array_binner import build_binary_arrays, show_binary_arrays  # Sementara dinonaktifkan

# Konfigurasi halaman
st.set_page_config(
    page_title="Deteksi & Severity Bercak Daun Kelapa Sawit",
    page_icon="🌴",
    layout="wide"
)

# Custom CSS untuk tampilan lebih compact
st.markdown("""
<style>
    /* Kurangi padding di container utama */
    .block-container {
        padding-top: 1rem;
        padding-bottom: 0.5rem;
        max-width: 95%;
    }
    
    /* Kurangi margin di header */
    h1 {
        margin-top: 0rem;
        margin-bottom: 0.5rem;
        font-size: 2rem;
    }
    
    h2, h3, h4 {
        margin-top: 0.3rem;
        margin-bottom: 0.3rem;
    }
    
    /* Sesuaikan ukuran metric card */
    [data-testid="stMetricValue"] {
        font-size: 1rem;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 0.85rem;
    }
    
    /* Kurangi spacing antar elemen */
    .element-container {
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ===========================
# KONFIGURASI MODEL
# ===========================
# Path absolut ke file model YOLOv8 yang telah ditraining
# Model ini adalah hasil training untuk deteksi bercak daun kelapa sawit
MODEL_PATH = "best_v15.pt"


# Fungsi load model, di-cache agar hanya dimuat sekali selama aplikasi berjalan
@st.cache_resource
def load_model():
    try:
        import torch
        import warnings
        
        # Nonaktifkan FutureWarning dari PyTorch 2.6+
        warnings.filterwarnings('ignore', category=FutureWarning)

        # Patch sementara torch.load agar menerima weights_only=False
        # diperlukan untuk model yang ditraining di Google Colab
        original_load = torch.load
        def patched_load(*args, **kwargs):
            kwargs['weights_only'] = False
            return original_load(*args, **kwargs)

        torch.load = patched_load
        try:
            model = YOLO(MODEL_PATH)
        finally:
            # Kembalikan torch.load ke fungsi aslinya
            torch.load = original_load

        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Fungsi wrapper: memanggil Modul 4.4 dan 4.5, lalu menggabungkan hasilnya
def calculate_severity(results, img_shape):
    # Hitung luas piksel bercak, daun, dan persentase severity (Modul 4.4)
    pixel_and_severity_data = calculate_pixel_areas_and_severity(results, img_shape)

    # Kategorikan severity menjadi skor dan label keparahan (Modul 4.5)
    category_data = categorize_severity(pixel_and_severity_data['severity'])

    # Gabungkan hasil kedua modul menjadi satu dictionary
    return {**pixel_and_severity_data, **category_data}

# Fungsi untuk menampilkan hasil deteksi sebagai overlay mask berwarna pada gambar asli
# Warna merah = Bercak_Daun, warna hijau = Daun_Utuh
def visualize_results(image, results, severity_data):
    # Konversi gambar PIL ke numpy array sebagai base image
    img_array = np.array(image).copy()
    h, w = img_array.shape[:2]

    # Buat layer overlay kosong untuk menampung warna mask
    overlay = np.zeros_like(img_array)

    # Validasi: pastikan model menghasilkan segmentation masks
    if not hasattr(results[0], 'masks') or results[0].masks is None:
        st.error("Error: Model tidak menghasilkan segmentation masks. "
                 "Pastikan menggunakan YOLOv8-segment.")
        return None

    masks = results[0].masks
    boxes = results[0].boxes

    for i, box in enumerate(boxes):
        # Ambil kelas objek: 0 = Bercak_Daun, 1 = Daun_Utuh
        cls = int(box.cls[0])

        # Konversi mask dari GPU tensor ke numpy array
        mask = masks.data[i].cpu().numpy()

        # Resize mask ke ukuran gambar asli jika berbeda resolusi
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # Ubah mask ke binary: piksel > 0.5 dianggap bagian dari objek
        mask_binary = (mask > 0.5).astype(np.uint8)

        # Tentukan warna overlay sesuai kelas (format RGB)
        if cls == 0:       # Bercak_Daun    - merah
            color = np.array([255, 0, 0], dtype=np.uint8)
        elif cls == 1:     # Daun_Utuh      - hijau
            color = np.array([0, 255, 0], dtype=np.uint8)
        else:              # Daun_Non_Sawit - biru
            color = np.array([0, 100, 255], dtype=np.uint8)

        # Terapkan warna ke area mask pada setiap channel RGB
        for c in range(3):
            overlay[:, :, c] = np.where(mask_binary == 1, color[c], overlay[:, :, c])

    # Blend overlay (40%) dengan gambar asli (60%) agar mask terlihat transparan
    alpha = 0.4
    img_array = cv2.addWeighted(overlay, alpha, img_array, 1 - alpha, 0)

    return img_array

def main():
    st.title("🌴 Deteksi & Perhitungan Severity Bercak Daun Kelapa Sawit")
    
    # Load model
    model = load_model()
    
    if model is None:
        st.error("❌ Model tidak dapat dimuat. Pastikan file best.pt ada di path yang benar.")
        return
    
    # Upload gambar di tengah
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        uploaded_file = st.file_uploader(
            "📤 Upload Gambar Daun Kelapa Sawit",
            type=['jpg', 'jpeg', 'png'],
            help="Pilih gambar untuk dianalisis"
        )
    
    image_to_process = None
    
    if uploaded_file is not None:
        image_to_process = Image.open(uploaded_file)
    
    # Proses gambar
    if image_to_process is not None:
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### 📷 Gambar Input")
            st.image(image_to_process, width=300)  # Lebar 300px
        
        with col2:
            st.markdown("#### 🔍 Hasil Deteksi")
            
            with st.spinner("Sedang melakukan deteksi..."):
                # Jalankan deteksi dengan confidence threshold 0.25
                results = model(image_to_process, conf=0.25, verbose=False)

                # Hitung luas piksel, severity, dan kategori keparahan
                severity_data = calculate_severity(results, image_to_process.size)

                # Cek apakah ada deteksi Daun_Non_Sawit (class 2)
                has_non_sawit = (
                    results[0].boxes is not None and
                    any(int(b.cls[0]) == 2 for b in results[0].boxes)
                )

                # Tampilkan gambar hasil deteksi dengan overlay mask
                result_img = visualize_results(image_to_process, results, severity_data)
                if result_img is not None:
                    st.image(result_img, width=300)

                if has_non_sawit:
                    st.warning("⚠️ Daun ini Bukan Daun Kelapa Sawit")
        
        # Tampilkan metrics sederhana
        st.write("")  # Spacing kecil
        
        metric_cols = st.columns(5)
        
        with metric_cols[0]:
            st.metric("Luas Piksel Bercak Daun", f"{severity_data['total_area_bercak']:,.0f} px")
        
        with metric_cols[1]:
            st.metric("Luas Piksel Daun Utuh", f"{severity_data['total_area_daun']:,.0f} px")
        
        with metric_cols[2]:
            st.metric("Tingkat Keparahan", f"{severity_data['severity']:.2f}%")
        
        with metric_cols[3]:
            st.metric("Skor", severity_data['skor'])
        
        with metric_cols[4]:
            kategori_emoji = {
                'Tidak Terserang': '🟢',
                'Ringan': '🟡',
                'Sedang': '🟠',
                'Berat': '🔴',
                'Sangat Berat': '🔴'
            }
            st.metric("Kategori", f"{kategori_emoji.get(severity_data['kategori'], '')} {severity_data['kategori']}")

        # Tampilkan representasi array piksel biner (0 = background, 1 = objek)
        # binary_data = build_binary_arrays(results, image_to_process.size)  # Sementara dinonaktifkan
        # show_binary_arrays(binary_data)  # Sementara dinonaktifkan

    else:
        st.info("👆 Upload gambar untuk memulai analisis")

if __name__ == "__main__":
    main()
