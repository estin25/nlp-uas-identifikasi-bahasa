# Skenario demo (2 menit)

Persiapan: `streamlit run app.py` sudah berjalan di http://localhost:8501 sebelum presentasi.
Jalankan ulang demo di komputer Anda agar `logs/log_demo.csv` berisi log Anda sendiri (hapus berkas log lama lebih dulu bila ingin log bersih).

1. **Input baru, biasa (±30 dtk).** Ketik kalimat yang Anda karang sendiri, mis. `Tiang jagi ka pasar mablanja sayur` atau kalimat Jawa/Sunda. Tunjukkan bahasa, keyakinan, probabilitas, waktu respons. Klik **Benar**.
2. **Input baru, sulit (±45 dtk).** `Apa kabar` (2 kata). Model menjawab **Tidak yakin** (dugaan Jawa 40%) padahal ini bahasa Indonesia. Jelaskan: teks pendek adalah kelemahan utama. Klik **Salah** → pilih **Indonesia** → **Kirim koreksi**.
3. **Input kosong (±20 dtk).** Kosongkan kotak, klik Identifikasi → pesan penolakan. Opsional: `12345 !!!`.
4. **Log (±25 dtk).** Buka `logs/log_demo.csv`: tunjukkan bahwa tidak ada isi teks, hanya panjang, label, keyakinan, waktu, umpan balik.

Cadangan bila aplikasi gagal terbuka: jalankan `python src/online.py "Apa kabar"` atau buka notebook `notebooks/UAS_Pipeline_Offline_Online.ipynb` bagian B.
Catat model yang dipakai: `v1.0` (tag Git `v1.0`).
