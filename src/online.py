"""Pipeline ONLINE: memuat model hasil tahap offline dan melayani input baru.

Aturan: tidak ada fit/pelatihan di sini. Teks pengguna hanya melewati preprocessing yang
SAMA dengan tahap offline (src/common.py::preprocess) lalu vectorizer dan model yang sudah dilatih.

Pemakaian cepat (tanpa aplikasi):
    python src/online.py "Tiang jagi ka pasar mablanja sayur"
"""
import csv
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone

import joblib

sys.path.insert(0, os.path.dirname(__file__))
from common import baca_config, preprocess  # noqa: E402

MAKS_KARAKTER = 1000
MIN_HURUF = 3
SANGAT_PENDEK = 3  # <= 3 kata: beri peringatan
LOG_KOLOM = ["waktu_utc", "event", "id_prediksi", "versi_model", "ambang", "panjang_karakter", "jumlah_kata", "status",
             "label_prediksi", "keyakinan", "waktu_respons_ms", "umpan_balik", "label_koreksi", "catatan"]


class PredictorBahasa:
    def __init__(self, versi=None, config_path="config.json", log_path="logs/log_demo.csv"):
        cfg = baca_config(config_path)
        self.versi = versi or cfg["versi_aktif"]
        entri = cfg["model"][self.versi]
        d = os.path.join(os.path.dirname(os.path.abspath(config_path)), "models", self.versi)
        self.vec = joblib.load(os.path.join(d, "tfidf.joblib"))
        self.model = joblib.load(os.path.join(d, "model.joblib"))
        with open(os.path.join(d, "label_map.json"), encoding="utf-8") as f:
            self.nama = json.load(f)["nama"]
        self.prep = entri["preprocessing"]["versi"]
        self.ambang = float(entri.get("ambang_keyakinan", {}).get("nilai", 0.0))
        self.log_path = log_path
        assert hasattr(self.model, "predict_proba"), "Model harus memberi probabilitas"

    # ------------------------------------------------------------------ validasi
    def validasi(self, teks):
        """(ok, pesan). Menolak input yang tidak dapat diproses secara bermakna."""
        if teks is None or not isinstance(teks, str):
            return False, "Masukan harus berupa teks."
        if not teks.strip():
            return False, "Teks kosong. Ketik satu kalimat atau frasa terlebih dahulu."
        if len(teks) > MAKS_KARAKTER:
            return False, f"Teks terlalu panjang (maksimal {MAKS_KARAKTER} karakter)."
        if sum(c.isalpha() for c in teks) < MIN_HURUF:
            return False, f"Teks harus memuat minimal {MIN_HURUF} huruf (bukan hanya angka atau simbol)."
        return True, ""

    # ------------------------------------------------------------------ inferensi
    def prediksi(self, teks):
        t0 = time.perf_counter()
        ok, pesan = self.validasi(teks)
        dasar = {"id_prediksi": uuid.uuid4().hex[:8], "versi_model": self.versi, "ambang": self.ambang,
                 "panjang_karakter": len(teks) if isinstance(teks, str) else 0,
                 "jumlah_kata": len(teks.split()) if isinstance(teks, str) else 0}
        if not ok:
            return {**dasar, "status": "ditolak", "pesan": pesan, "label": None, "nama": None, "keyakinan": None,
                    "probabilitas": {}, "peringatan": [], "waktu_ms": round((time.perf_counter() - t0) * 1000, 2)}
        bersih = preprocess(teks, self.prep)
        if sum(c.isalpha() for c in re.sub(r"x(?:url|email|nomor)x", " ", bersih)) < MIN_HURUF:
            return {**dasar, "status": "ditolak", "label": None, "nama": None, "keyakinan": None,
                    "probabilitas": {}, "peringatan": [], "waktu_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "pesan": "Teks hanya berisi tautan, email, atau nomor telepon; tidak ada kata untuk diidentifikasi."}
        proba = self.model.predict_proba(self.vec.transform([bersih]))[0]
        urut = proba.argsort()[::-1]
        label = str(self.model.classes_[urut[0]])
        yakin = float(proba[urut[0]])
        status = "yakin" if yakin >= self.ambang else "ragu"
        peringatan = []
        if dasar["jumlah_kata"] <= SANGAT_PENDEK:
            peringatan.append("Teks sangat pendek (3 kata atau kurang): akurasi lebih rendah.")
        if status == "ragu":
            peringatan.append("Model tidak yakin. Coba tulis kalimat yang lebih panjang.")
        return {**dasar, "status": status, "pesan": "", "label": label, "nama": self.nama[label],
                "keyakinan": round(yakin, 4), "teks_bersih": bersih,
                "probabilitas": {str(self.model.classes_[i]): round(float(proba[i]), 4) for i in urut},
                "peringatan": peringatan, "waktu_ms": round((time.perf_counter() - t0) * 1000, 2)}

    # ----------------------------------------------------------------- log anonim
    def _tulis(self, baris):
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        baru = not os.path.exists(self.log_path)
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOG_KOLOM)
            if baru:
                w.writeheader()
            w.writerow({k: baris.get(k, "") for k in LOG_KOLOM})

    def catat_prediksi(self, hasil, catatan=""):
        """Log TANPA isi teks (anonim): hanya panjang, status, label, keyakinan, waktu respons."""
        self._tulis({"waktu_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": "prediksi",
                     "id_prediksi": hasil["id_prediksi"], "versi_model": hasil["versi_model"],
                     "ambang": hasil["ambang"], "panjang_karakter": hasil["panjang_karakter"], "jumlah_kata": hasil["jumlah_kata"],
                     "status": hasil["status"], "label_prediksi": hasil["label"] or "",
                     "keyakinan": hasil["keyakinan"] if hasil["keyakinan"] is not None else "",
                     "waktu_respons_ms": hasil["waktu_ms"], "catatan": catatan or hasil.get("pesan", "")})

    def catat_umpan_balik(self, hasil, benar, label_koreksi=""):
        self._tulis({"waktu_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": "umpan_balik",
                     "id_prediksi": hasil["id_prediksi"], "versi_model": hasil["versi_model"],
                     "umpan_balik": "benar" if benar else "salah", "label_koreksi": "" if benar else label_koreksi})


if __name__ == "__main__":
    p = PredictorBahasa()
    for kalimat in (sys.argv[1:] or ["Tiang jagi ka pasar mablanja sayur"]):
        print(json.dumps(p.prediksi(kalimat), ensure_ascii=False, indent=2))
