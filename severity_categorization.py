# Modul Program 4.5: Kategorisasi Tingkat Keparahan
# Mengkategorikan severity berdasarkan metode Cameron et al., 2024
# Rentang kategori:
#   Skor 0: Tidak ada Serangan (0%)
#   Skor 1: Serangan Ringan    (0,1 - 24,9%)
#   Skor 2: Serangan Sedang    (25  - 49,9%)
#   Skor 3: Serangan Berat     (50  - 74,9%)
#   Skor 4: Serangan Sangat Berat (> 75%)


# Fungsi untuk menentukan skor dan kategori keparahan berdasarkan nilai severity (%)
def categorize_severity(severity):
    # Tentukan skor dan label kategori berdasarkan nilai severity
    if severity == 0:
        skor = 0
        kategori_full = "Tidak ada Serangan (0%)"
    elif severity < 25:
        skor = 1
        kategori_full = "Serangan Ringan (0,1-24,9%)"
    elif severity < 50:
        skor = 2
        kategori_full = "Serangan Sedang (25-49,9%)"
    elif severity < 75:
        skor = 3
        kategori_full = "Serangan Berat (50-74,9%)"
    else:
        skor = 4
        kategori_full = "Serangan Sangat Berat (>75%)"

    # Pemetaan skor ke nama kategori singkat dan warna untuk visualisasi
    kategori_map = {
        0: ("Tidak Terserang", "green"),
        1: ("Ringan",          "yellow"),
        2: ("Sedang",          "orange"),
        3: ("Berat",           "red"),
        4: ("Sangat Berat",    "darkred")
    }

    kategori, color = kategori_map[skor]

    return {
        'skor':          skor,
        'kategori':      kategori,
        'kategori_full': kategori_full,
        'color':         color
    }
