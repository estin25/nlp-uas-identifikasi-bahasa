"""Uji otomatis untuk preprocessing dan split. Jalankan: python tests/test_common.py
(atau `pytest tests/` bila pytest terpasang)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import bagi_per_id, galat_sumber, muat_nusax, potong_kata, preprocess  # noqa: E402


def test_v1_mereproduksi_kelemahan_uts():
    # Kelemahan UTS yang terdokumentasi: angka ikut dikurangi.
    assert preprocess("rp 50.000", "v1") == "rp 50 00"
    assert preprocess("untuk 1000 anak", "v1") == "untuk 100 anak"


def test_v2_angka_aman_huruf_tetap_dikurangi():
    assert preprocess("rp 50.000", "v2") == "rp 50 000"
    assert preprocess("untuk 1000 anak", "v2") == "untuk 1000 anak"
    assert preprocess("ring 5111", "v2") == "ring 5111"
    assert preprocess("tolong naeeeeeeee bales", "v2") == "tolong naee bales"
    assert preprocess("sialannnn!", "v2") == "sialann"


def test_v2_kata_asli_email_nomor_tidak_dianggap_placeholder():
    assert preprocess("Kirim email dan nomor ya", "v2") == "kirim email dan nomor ya"


def test_v2_privasi_dimasker():
    assert "xurlx" in preprocess("lihat https://contoh.id/abc sekarang", "v2")
    assert "xemailx" in preprocess("hubungi budi@contoh.co.id ya", "v2")
    for telp in ["0812-3456-7890", "+62 812 3456 7890", "081234567890", "(0361) 226656"]:
        assert "xnomorx" in preprocess(f"telp {telp} segera", "v2"), telp


def test_v2_harga_dan_angka_besar_tidak_dikira_telepon():
    for harga in ["15.000.000", "1.000.000.000", "250000", "35 ribu"]:
        assert "xnomorx" not in preprocess(f"harga {harga} saja", "v2"), harga


def test_v3_mempertahankan_tanda_hubung_dalam_kata():
    assert preprocess("Masakan rata-rata ora enak - banget", "v3") == "masakan rata-rata ora enak banget"
    assert preprocess("rata-rata", "v2") == "rata rata"


def test_input_kosong_dan_tidak_valid():
    assert preprocess("", "v2") == ""
    assert preprocess("   \n ", "v2") == ""
    assert preprocess(None, "v2") == ""
    assert preprocess(float("nan"), "v2") == ""
    assert preprocess("!!! ??? ...", "v2") == ""


def test_galat_sumber_dan_potong_kata():
    assert galat_sumber("#ERROR!") and galat_sumber(" #error! ")
    assert not galat_sumber("Mantap pisan")
    assert potong_kata("a b c d e", 3) == "a b c"


def test_split_identik_uts():
    df = bagi_per_id(muat_nusax())
    assert df["split"].value_counts().to_dict() == {"train": 3200, "validation": 400, "test": 400}
    assert (df.groupby("id")["split"].nunique() == 1).all()
    urut = [df[df.lang == "ban"].iloc[i]["split"] for i in range(15)]
    # urutan 15 baris Bali pertama dari keluaran notebook UTS
    assert urut == ["train", "validation", "test", "train", "train", "train", "train", "train",
                    "train", "train", "train", "test", "validation", "train", "train"]


if __name__ == "__main__":
    n = 0
    for nama, fn in list(globals().items()):
        if nama.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("lulus:", nama)
    print(f"{n} uji lulus")
