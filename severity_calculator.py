# Modul Program 4.4: Perhitungan Luas Piksel dan Severity
# Menghitung luas area penyakit dari segmentation mask hasil deteksi YOLOv8-segment

import numpy as np
import cv2


# Fungsi untuk menghitung luas area dari satu segmentation mask
# Cara kerja: menghitung jumlah piksel yang bernilai lebih dari 0
# Piksel bernilai > 0 berarti piksel tersebut merupakan bagian dari objek
def calculate_mask_area(mask):
    return np.sum(mask > 0)


# Fungsi utama untuk menghitung total luas piksel bercak, daun, dan severity
# Parameter results  : hasil deteksi dari model YOLOv8-segment
# Parameter img_shape: ukuran gambar input (width, height)
def calculate_pixel_areas_and_severity(results, img_shape):
    # Inisialisasi akumulator luas piksel dan jumlah objek
    total_area_bercak = 0
    total_area_daun = 0
    num_bercak = 0
    num_daun = 0

    # Validasi: pastikan model menghasilkan segmentation masks
    if not hasattr(results[0], 'masks') or results[0].masks is None:
        raise AttributeError(
            "Hasil deteksi tidak memiliki segmentation masks. "
            "Pastikan menggunakan model YOLOv8-segment (bukan YOLOv8-detect)."
        )

    masks = results[0].masks
    boxes = results[0].boxes

    # Iterasi setiap objek yang terdeteksi
    for i, box in enumerate(boxes):
        # Ambil kelas objek: 0 = Bercak_Daun, 1 = Daun_Utuh
        cls = int(box.cls[0])

        # Konversi mask dari GPU tensor ke numpy array
        mask = masks.data[i].cpu().numpy()

        # Resize mask ke ukuran gambar asli agar jumlah piksel konsisten
        # dengan representasi array biner (img_shape = (width, height))
        w, h = img_shape
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # Binarisasi mask sebelum menghitung luas (piksel > 0.5 = objek)
        mask = (mask > 0.5).astype(np.uint8)

        # Hitung luas area objek berdasarkan jumlah piksel dalam mask
        area = calculate_mask_area(mask)

        # Akumulasikan luas piksel sesuai kelas objek
        if cls == 0:    # Bercak_Daun
            total_area_bercak += area
            num_bercak += 1
        elif cls == 1:  # Daun_Utuh
            total_area_daun += area
            num_daun += 1

    # Hitung severity dengan rumus: (Total Area Bercak / Total Area Daun Keseluruhan) x 100%
    # Total Area Daun Keseluruhan = Bercak_Daun + Daun_Utuh (karena mask tidak overlap)
    # Jika tidak ada daun terdeteksi sama sekali, severity = 0 untuk menghindari pembagian nol
    total_area_daun_keseluruhan = total_area_bercak + total_area_daun
    if total_area_daun_keseluruhan > 0:
        severity = (total_area_bercak / total_area_daun_keseluruhan) * 100
    else:
        severity = 0

    return {
        'total_area_bercak': total_area_bercak,
        'total_area_daun':   total_area_daun,
        'num_bercak':        num_bercak,
        'num_daun':          num_daun,
        'severity':          severity
    }
