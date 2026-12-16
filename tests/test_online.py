"""Uji pipeline online. Jalankan: python tests/test_online.py"""
import csv
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from online import LOG_KOLOM, PredictorBahasa  # noqa: E402

LOG = os.path.join(tempfile.mkdtemp(), "log.csv")
P = PredictorBahasa(log_path=LOG)


def test_input_ditolak():
    for teks, kata in [("", "kosong"), ("   \n", "kosong"), (None, "teks"), ("12345 !!!", "huruf"),
                       ("ab", "huruf"), ("https://contoh.id", "tautan"), ("a" * 1001, "panjang")]:
        h = P.prediksi(teks)
        assert h["status"] == "ditolak" and kata in h["pesan"].lower(), (teks, h)
        assert h["label"] is None


def test_prediksi_empat_bahasa():
    for teks, label in [("Tiang jagi ka pasar mablanja sayur", "ban"), ("Aku arep lunga menyang pasar tuku sayur", "jav"),
                        ("Hatur nuhun parantos ngabantosan abdi", "sun"), ("Saya akan pergi ke pasar membeli sayur", "ind")]:
        h = P.prediksi(teks)
        assert h["label"] == label and h["status"] == "yakin", (teks, h)
        assert abs(sum(h["probabilitas"].values()) - 1) < 1e-3


def test_ambang_membuat_status_ragu():
    h = P.prediksi("Apa kabar")  # kasus nyata: ditebak Jawa dengan keyakinan ~0,40
    assert h["keyakinan"] < P.ambang and h["status"] == "ragu" and h["peringatan"]


def test_waktu_respons_cepat():
    P.prediksi("Tiang jagi ka pasar")  # pemanasan
    assert P.prediksi("Tiang jagi ka pasar")["waktu_ms"] < 200


def test_log_anonim_tanpa_isi_teks():
    rahasia = "RAHASIA budi@contoh.co.id 0812-3456-7890 abc"
    h = P.prediksi(rahasia)
    P.catat_prediksi(h)
    h2 = P.prediksi("Tiang jagi ka pasar mablanja sayur")
    P.catat_prediksi(h2)
    P.catat_umpan_balik(h2, benar=False, label_koreksi="jav")
    isi = open(LOG, encoding="utf-8").read()
    assert "RAHASIA" not in isi and "budi" not in isi and "0812" not in isi and "pasar" not in isi
    baris = list(csv.DictReader(open(LOG, encoding="utf-8")))
    assert list(baris[0].keys()) == LOG_KOLOM and [b["event"] for b in baris] == ["prediksi", "prediksi", "umpan_balik"]
    assert baris[2]["umpan_balik"] == "salah" and baris[2]["label_koreksi"] == "jav"


if __name__ == "__main__":
    n = 0
    for nama, fn in list(globals().items()):
        if nama.startswith("test_") and callable(fn):
            fn(); n += 1; print("lulus:", nama)
    print(f"{n} uji lulus")
