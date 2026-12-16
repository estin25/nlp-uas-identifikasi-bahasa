"""Fungsi bersama untuk pipeline offline (pelatihan) dan online (aplikasi).

Satu sumber kebenaran: preprocessing yang dipakai saat melatih HARUS sama dengan
yang dipakai aplikasi saat menerima input baru. Karena itu aplikasi mengimpor
fungsi dari berkas ini, bukan menyalin ulang.
"""
import json
import os
import re

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
BAHASA = {  # kode: (nama tampilan, nama folder di repositori NusaX)
    "ban": ("Bali", "balinese"),
    "jav": ("Jawa", "javanese"),
    "sun": ("Sunda", "sundanese"),
    "ind": ("Indonesia", "indonesian"),
}
BASE_URL = "https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets/sentiment"
SPLIT_SUMBER = {"train": "train.csv", "validation": "valid.csv", "test": "test.csv"}
VERSI_PREPROCESSING = ("v1", "v2", "v3")


# --------------------------------------------------------------------------- data
def muat_nusax(cache_dir="data/raw"):
    """Unduh 4 bahasa NusaX-Senti (12 berkas CSV), simpan salinan lokal, gabungkan."""
    os.makedirs(cache_dir, exist_ok=True)
    bagian = []
    for kode, (nama, folder) in BAHASA.items():
        for nama_split, fn in SPLIT_SUMBER.items():
            lokal = os.path.join(cache_dir, f"{folder}_{fn}")
            if not os.path.exists(lokal):
                pd.read_csv(f"{BASE_URL}/{folder}/{fn}").to_csv(lokal, index=False)
            d = pd.read_csv(lokal)
            d["lang"], d["nama_bahasa"], d["source_split"] = kode, nama, nama_split
            bagian.append(d)
    return pd.concat(bagian, ignore_index=True)


def bagi_per_id(df, seed=SEED):
    """Split 80:10:10 per ID unik (identik dengan UTS): terjemahan satu kalimat
    selalu berada pada split yang sama sehingga tidak ada kebocoran."""
    assert (df.groupby("id")["lang"].nunique() == 4).all(), "Setiap ID harus punya 4 bahasa"
    ids = sorted(df["id"].unique())
    id_train, id_sisa = train_test_split(ids, test_size=0.20, random_state=seed, shuffle=True)
    id_val, id_test = train_test_split(id_sisa, test_size=0.50, random_state=seed, shuffle=True)
    peta = {**{i: "train" for i in id_train}, **{i: "validation" for i in id_val},
            **{i: "test" for i in id_test}}
    out = df.copy()
    out["split"] = out["id"].map(peta)
    assert (out.groupby("id")["split"].nunique() == 1).all()
    assert out["split"].value_counts().to_dict() == {"train": 3200, "validation": 400, "test": 400}
    return out


def galat_sumber(teks):
    """Galat yang terbawa dari data sumber, mis. '#ERROR!' (ID 778, bahasa Sunda)."""
    return str(teks).strip().upper().startswith("#ERROR")


# ------------------------------------------------------------------ preprocessing
# v1 = persis UTS (dipertahankan hanya sebagai pembanding "sebelum perbaikan").
# v2 = perbaikan UTS: pengurangan huruf berulang hanya untuk HURUF (angka aman),
#      placeholder berupa token non-kata, regex telepon tidak menelan harga/angka besar.
# v3 = v2 + tanda hubung di dalam kata dipertahankan (rata-rata, jaje-jaje).
_URL = r"https?://\S+|www\.\S+"
_EMAIL = r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b"
_TELP_V1 = r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)"
_TELP_V2 = r"(?<![\w.,])(?:\+62|62|0)[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,5}(?!\w)"


def preprocess(teks, versi="v2"):
    if versi not in VERSI_PREPROCESSING:
        raise ValueError(f"versi tidak dikenal: {versi}")
    if teks is None or (isinstance(teks, float) and pd.isna(teks)):
        return ""
    t = str(teks).lower()
    if versi == "v1":
        t = re.sub(_URL, " url ", t)
        t = re.sub(_EMAIL, " email ", t)
        t = re.sub(_TELP_V1, " nomor ", t)
        t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
        t = re.sub(r"(.)\1{2,}", r"\1\1", t)
        return re.sub(r"\s+", " ", t).strip()
    # v2 dan v3
    t = re.sub(_URL, " xurlx ", t)
    t = re.sub(_EMAIL, " xemailx ", t)
    t = re.sub(_TELP_V2, " xnomorx ", t)
    if versi == "v2":
        t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    else:  # v3: simpan '-' yang berada di antara dua karakter kata
        t = re.sub(r"[^\w\s-]", " ", t, flags=re.UNICODE)
        t = re.sub(r"(?<!\w)-|-(?!\w)", " ", t)
    t = re.sub(r"([^\W\d_])\1{2,}", r"\1\1", t)  # hanya huruf; angka tidak diubah
    return re.sub(r"\s+", " ", t).strip()


def potong_kata(teks, k):
    """Ambil k kata pertama; dipakai untuk uji ketahanan pada teks sangat pendek."""
    return " ".join(str(teks).split()[:k])


# ------------------------------------------------------------------------ config
CONFIG_PATH = "config.json"


def baca_config(path=CONFIG_PATH):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def simpan_config(cfg, path=CONFIG_PATH):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
