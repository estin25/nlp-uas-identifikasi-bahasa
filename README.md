# Identifikasi Bahasa Daerah (Bali · Jawa · Sunda · Indonesia)

Project UAS Individu – Pemrosesan Bahasa Alami (MKP04), UHN I Gusti Bagus Sugriwa Denpasar.
Estin · NIM 2313231014 · Dosen: I Made Anom Mahartha Dinata.
Lanjutan Project UTS: NusaX-Senti, TF-IDF karakter n-gram.

Repositori ini berisi **pipeline offline** (membangun dan mengevaluasi model) dan **pipeline online**
(aplikasi lokal Streamlit yang memuat model tersimpan, tanpa melatih ulang).

**Versi model yang dipakai pada demo:** `v1.0` (tag Git: `v1.0`).

## Hasil singkat (test, 400 kalimat, model Logistic Regression)

| Kondisi teks | macro-F1 | Jumlah salah |
|---|---|---|
| Kalimat penuh | 0,9975 | 1 |
| 8 kata pertama | 0,985 | 6 |
| 5 kata pertama | 0,925 | 30 |
| 3 kata pertama | 0,848 | 61 |

Teks sangat pendek adalah kelemahan utama; aplikasi menjawab *tidak yakin* bila keyakinan < 0,50.
Angka lengkap: `results/v1.0/hasil_evaluasi.csv`.

## Isi repositori

| Berkas/folder | Fungsi |
|---|---|
| `app.py` | Aplikasi online (Streamlit): input teks, prediksi, probabilitas, umpan balik Benar/Salah |
| `src/common.py` | Fungsi bersama: unduh data, split per ID, preprocessing v1/v2/v3, baca/tulis `config.json` |
| `src/train_offline.py` | Pipeline offline: preprocessing, TF-IDF (fit hanya train), baseline + pembanding, pemilihan konfigurasi lewat validation, simpan model |
| `src/evaluate_test.py` | Evaluasi sekali pada test: macro-F1, CI bootstrap, confusion matrix, daftar kesalahan, waktu respons |
| `src/train_v11.py` | Eksperimen perbaikan v1.1 (augmentasi untuk teks pendek); **ditolak** oleh aturan penerimaan yang ditetapkan di awal |
| `src/kalibrasi_ambang.py` | Menetapkan ambang keyakinan (hanya dari validation) |
| `src/dampak_ambang.py` | Melaporkan dampak ambang (sebelum/sesudah) pada test dan data uji baru |
| `src/online.py` | Kelas `PredictorBahasa`: memuat model, validasi input, prediksi, log anonim, umpan balik |
| `models/v1.0/` | `tfidf.joblib`, `model.joblib` (terpilih), `model_baseline_lr.joblib`, `model_pembanding_svc.joblib`, `label_map.json` |
| `config.json` | Seed, versi pustaka, konfigurasi vectorizer/model, ambang, versi aktif, eksperimen ditolak |
| `data/data_bersih.csv`, `data/split_indices.csv` | Data bersih dan penetapan split (train/validation/test) per ID |
| `data/uji_baru.csv` | 24 kalimat uji baru (ditulis untuk project ini, bukan dari NusaX) |
| `results/` | Tabel hasil: ablasi, tuning, evaluasi, kesalahan, ambang, dampak ambang |
| `logs/log_demo.csv` | Contoh log anonim dari sesi demo (tanpa isi teks) |
| `notebooks/UAS_Pipeline_Offline_Online.ipynb` | Ringkasan pipeline offline dan online (sudah dijalankan) |
| `tests/` | Uji otomatis (`test_common.py`, `test_online.py`) |
| `docs/img/` | Tangkapan layar aplikasi |

## Instalasi

Python 3.12+ disarankan (diuji pada 3.13).

```bash
git clone https://github.com/estin25/nlp-uas-identifikasi-bahasa
cd nlp-uas-identifikasi-bahasa
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Jika file model berukuran besar dan disimpan dengan Git LFS, jalankan `git lfs pull`
(total folder models/v1.0 hanya sekitar 1,7 MB sehingga tidak perlu LFS).

## Menjalankan pipeline online (tanpa melatih ulang)

```bash
streamlit run app.py          # buka http://localhost:8501
python src/online.py "Tiang jagi ka pasar mablanja sayur"   # via baris perintah
```

Memuat model dari Python:

```python
import sys; sys.path.insert(0, "src")
from online import PredictorBahasa
p = PredictorBahasa()                      # memuat models/<versi_aktif>/ tanpa melatih ulang
hasil = p.prediksi("Hatur nuhun parantos ngabantosan abdi")
print(hasil["nama"], hasil["keyakinan"], hasil["status"])
```

### Contoh masukan dan keluaran

| Masukan | Keluaran |
|---|---|
| `Aku arep lunga menyang pasar tuku sayur` | Bahasa Jawa, keyakinan 88% (yakin) |
| `Hatur nuhun parantos ngabantosan abdi` | Bahasa Sunda, keyakinan 100% (yakin) |
| `Apa kabar` | Dugaan Jawa 40%, status **ragu** (teks sangat pendek; sebenarnya bahasa Indonesia) |
| *(kosong)* | Ditolak: "Teks kosong. Ketik satu kalimat atau frasa terlebih dahulu." |
| `12345 !!!` | Ditolak: "Teks harus memuat minimal 3 huruf" |

## Menjalankan pipeline offline (membangun ulang model)

```bash
python src/train_offline.py            # unduh NusaX, latih, pilih via validation, simpan models/v1.0/
python src/evaluate_test.py v1.0       # evaluasi test (dijalankan sekali setelah konfigurasi dikunci)
python src/kalibrasi_ambang.py v1.0    # ambang keyakinan dari validation
python src/dampak_ambang.py v1.0       # dampak ambang pada test dan data uji baru
python tests/test_common.py && python tests/test_online.py
```

Data diunduh otomatis dari repositori NusaX ke `data/raw/` (tidak disertakan di Git).
Hasil dapat berbeda sedikit bila versi pustaka berbeda dari `config.json` → `lingkungan`.

## Log anonim dan umpan balik

`logs/log_demo.csv` hanya mencatat waktu UTC, id acak prediksi, versi model, panjang teks (karakter/kata),
status, label, keyakinan, waktu respons, serta umpan balik (benar/salah dan label koreksi).
**Isi teks pengguna tidak disimpan.** Tidak ada kredensial atau data pribadi di repositori ini.

## Siklus umpan balik → perbaikan → versi baru

Umpan balik dan analisis kesalahan menunjukkan kegagalan terutama pada teks 1–3 kata dan input tanpa huruf.
Perbaikan: (1) validasi input di aplikasi; (2) percobaan augmentasi v1.1 yang **ditolak** oleh aturan
penerimaan yang dinyatakan sebelumnya (`config.json` → `eksperimen_ditolak`); (3) ambang keyakinan 0,50
dikalibrasi pada validation lalu dimuat aplikasi dari `config.json`. Detail pada laporan.

## Sumber dan lisensi

- **Data:** NusaX-Senti (Winata dkk., EACL 2023), https://github.com/IndoNLP/nusax, lisensi data CC-BY-SA.
  Data turunan di folder `data/` mengikuti lisensi yang sama.
- **Kode:** repositori ini, lisensi MIT (lihat `LICENSE`). Kode NusaX asli berlisensi Apache-2.0.
- **Model:** dilatih sendiri pada data NusaX; tidak memakai model pralatih pihak ketiga.
- **Pustaka:** scikit-learn, pandas, numpy, scipy, joblib, matplotlib, Streamlit.
- **Bantuan AI:** kode dan draf dokumen dibantu Claude (Anthropic); seluruh angka diverifikasi ulang dari
  berkas `results/` dan seluruh uji otomatis dijalankan. Kalimat di `data/uji_baru.csv` ditulis oleh AI
  dan perlu diverifikasi penutur asli.

## Batasan

Akurasi turun pada teks ≤ 3 kata; hanya empat bahasa (tidak ada kelas "lainnya"); bahasa Indonesia, Jawa, Sunda,
dan Bali berbagi banyak kosakata; data berdomain ulasan/media sosial NusaX.
