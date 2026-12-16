"""Pipeline OFFLINE: membangun model identifikasi bahasa (ban/jav/sun/ind).

Jalankan dari akar repositori:  python src/train_offline.py

ATURAN KETAT: skrip ini hanya memakai data TRAIN dan VALIDATION.
Data TEST tidak di-skor, tidak di-transform, dan tidak dipakai memilih apa pun;
evaluasi test dilakukan terpisah (src/evaluate_test.py) setelah model dikunci.

Aturan seleksi (ditetapkan SEBELUM melihat hasil, disimpan di config.json):
  skor = (macro-F1 validation penuh, rata-rata macro-F1 validation yang dipotong
          3 kata & 5 kata, lalu C terkecil)  -> diurutkan menurun / menaik
  - v1 (preprocessing UTS) hanya pembanding "sebelum perbaikan", bukan kandidat.
  - Pemenang antara Logistic Regression dan LinearSVC: kunci sama; bila seri, pilih
    Logistic Regression (memberi probabilitas untuk skor keyakinan di aplikasi).
  - Model akhir dilatih pada TRAIN saja (validation tidak digabung).
"""
import json
import os
import platform
import sys
import time
from datetime import date

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(__file__))
from common import (SEED, VERSI_PREPROCESSING, bagi_per_id, baca_config, galat_sumber,  # noqa: E402
                    muat_nusax, potong_kata, preprocess, simpan_config)

VEC_PARAMS = dict(analyzer="char_wb", ngram_range=(1, 4), min_df=2,
                  sublinear_tf=True, norm="l2", lowercase=False)  # sama dengan UTS
GRID_C = {"lr": [0.1, 1, 10, 100], "svc": [0.01, 0.1, 1, 10]}
C_REFERENSI = {"lr": 10, "svc": 1}
KANDIDAT_VERSI = ("v2", "v3")
POTONG = (3, 5)
DIR_MODEL = "models/v1.0"


def buat_model(jenis, C):
    if jenis == "lr":
        return LogisticRegression(C=C, max_iter=2000, random_state=SEED)
    return LinearSVC(C=C, max_iter=20000, dual="auto", random_state=SEED)


def kunci(baris):
    """Makin kecil makin baik: (-F1 penuh, -rata-rata F1 teks pendek, C)."""
    return (-round(baris["f1_val"], 6), -round(baris["f1_val_pendek"], 6), baris["C"])


def skor_validasi(vec, model, val, versi):
    """Macro-F1 pada validation penuh dan pada validation dipotong 3 & 5 kata."""
    y = val["lang"].values
    hasil = {"f1_val": f1_score(y, model.predict(vec.transform(val["text_clean"])), average="macro")}
    pendek = []
    for k in POTONG:
        teks = [preprocess(potong_kata(t, k), versi) for t in val["text"]]
        f = f1_score(y, model.predict(vec.transform(teks)), average="macro")
        hasil[f"f1_val_{k}kata"] = f
        pendek.append(f)
    hasil["f1_val_pendek"] = float(np.mean(pendek))
    return hasil


def siapkan(df, versi):
    d = df.copy()
    d["text_clean"] = d["text"].apply(lambda t: preprocess(t, versi))
    return d


def main():
    t0 = time.time()
    os.makedirs(DIR_MODEL, exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    # ---- 1. Data dan split (identik dengan UTS) -------------------------------
    df = bagi_per_id(muat_nusax())
    df["galat_sumber"] = df["text"].apply(galat_sumber)
    print("Split:", df["split"].value_counts().to_dict(), "| baris galat sumber:",
          int(df["galat_sumber"].sum()), df[df.galat_sumber][["id", "lang", "split"]].values.tolist())
    layak = df[~df["galat_sumber"]]  # baris galat dikeluarkan dari fit dan skor

    # ---- 2. Verifikasi reproduksi UTS: v1 pada 3.200 train penuh -> 14.610 fitur ----
    d1 = siapkan(df, "v1")
    v_uts = TfidfVectorizer(**VEC_PARAMS).fit(d1[d1.split == "train"]["text_clean"])
    assert len(v_uts.get_feature_names_out()) == 14610, "Tidak cocok dengan UTS (14.610 fitur)"
    print("Reproduksi UTS: 14.610 fitur (cocok)")

    # ---- 3. Ablasi preprocessing (validation saja) pada konfigurasi referensi -------
    baris = []
    data_versi = {}
    for versi in VERSI_PREPROCESSING:
        d = siapkan(layak, versi)
        data_versi[versi] = d
        tr, va = d[d.split == "train"], d[d.split == "validation"]
        vec = TfidfVectorizer(**VEC_PARAMS).fit(tr["text_clean"])
        Xtr = vec.transform(tr["text_clean"])
        for jenis in ("lr", "svc"):
            m = buat_model(jenis, C_REFERENSI[jenis]).fit(Xtr, tr["lang"])
            baris.append({"versi": versi, "model": jenis, "C": C_REFERENSI[jenis],
                          "n_fitur": Xtr.shape[1], **skor_validasi(vec, m, va, versi)})
    abl = pd.DataFrame(baris)
    ringkas = (abl[abl.versi.isin(KANDIDAT_VERSI)].groupby("versi")[["f1_val", "f1_val_pendek"]].mean())
    ringkas["_k1"] = -ringkas["f1_val"].round(6)
    ringkas["_k2"] = -ringkas["f1_val_pendek"].round(6)
    versi_terpilih = ringkas.sort_values(["_k1", "_k2"]).index[0]  # seri -> urutan nama (v2 lebih sederhana)
    abl["dipilih"] = abl["versi"] == versi_terpilih
    abl.to_csv("results/ablasi_preprocessing_validasi.csv", index=False)
    print("\nAblasi preprocessing (validation):\n", abl.round(4).to_string(index=False))
    print("Versi preprocessing terpilih:", versi_terpilih)

    # ---- 4. Tuning C per model dengan versi terpilih (validation saja) --------------
    d = data_versi[versi_terpilih]
    tr, va = d[d.split == "train"], d[d.split == "validation"]
    vec = TfidfVectorizer(**VEC_PARAMS)
    Xtr = vec.fit_transform(tr["text_clean"])  # fit HANYA pada train
    baris, model_jadi, waktu_latih = [], {}, {}
    for jenis, grid in GRID_C.items():
        for C in grid:
            t1 = time.time()
            m = buat_model(jenis, C).fit(Xtr, tr["lang"])
            baris.append({"model": jenis, "C": C, "latih_detik": round(time.time() - t1, 2),
                          **skor_validasi(vec, m, va, versi_terpilih)})
            model_jadi[(jenis, C)] = m
    tun = pd.DataFrame(baris)
    tun["kunci"] = tun.apply(kunci, axis=1)
    terbaik = {j: tun[tun.model == j].sort_values("kunci").iloc[0] for j in GRID_C}
    pilihan = {j: (j, float(terbaik[j]["C"])) for j in GRID_C}
    # pemenang antar-model: kunci yang sama; seri -> LR
    urut = sorted(GRID_C, key=lambda j: (terbaik[j]["kunci"][0], terbaik[j]["kunci"][1],
                                         0 if j == "lr" else 1))
    pemenang = urut[0]
    tun["dipilih_per_model"] = tun.apply(lambda r: r["C"] == terbaik[r["model"]]["C"], axis=1)
    tun["model_terpilih"] = tun.apply(lambda r: r["model"] == pemenang and r["C"] == terbaik[pemenang]["C"], axis=1)
    tun.drop(columns="kunci").to_csv("results/tuning_validasi.csv", index=False)
    print("\nTuning (validation):\n", tun.drop(columns="kunci").round(4).to_string(index=False))
    print("Terbaik per model:", {j: float(terbaik[j]["C"]) for j in GRID_C}, "| model terpilih:", pemenang)

    # ---- 5. Simpan model dan komponen pendukung --------------------------------------
    nama_model = {"lr": "Logistic Regression (baseline)", "svc": "LinearSVC (pembanding)"}
    joblib.dump(vec, f"{DIR_MODEL}/tfidf.joblib")
    joblib.dump(model_jadi[("lr", terbaik["lr"]["C"])], f"{DIR_MODEL}/model_baseline_lr.joblib")
    joblib.dump(model_jadi[("svc", terbaik["svc"]["C"])], f"{DIR_MODEL}/model_pembanding_svc.joblib")
    joblib.dump(model_jadi[(pemenang, terbaik[pemenang]["C"])], f"{DIR_MODEL}/model.joblib")
    kelas = sorted(set(tr["lang"]))
    with open(f"{DIR_MODEL}/label_map.json", "w", encoding="utf-8") as f:
        json.dump({"kelas": kelas,
                   "nama": {"ban": "Bahasa Bali", "jav": "Bahasa Jawa", "sun": "Bahasa Sunda",
                            "ind": "Bahasa Indonesia"}}, f, indent=2, ensure_ascii=False)

    out = d[["id", "lang", "split", "text", "text_clean"]].copy()
    out["galat_sumber"] = False
    gal = df[df.galat_sumber][["id", "lang", "split", "text"]].copy()
    gal["text_clean"], gal["galat_sumber"] = "", True
    pd.concat([out, gal], ignore_index=True).sort_values(["id", "lang"]).to_csv("data/data_bersih.csv", index=False)
    df[["id", "lang", "split"]].sort_values(["id", "lang"]).to_csv("data/split_indices.csv", index=False)

    config = {
        "versi_model": "v1.0", "tanggal_dibuat": str(date.today()), "seed": SEED,
        "dataset": {"nama": "NusaX-Senti", "sumber": "https://github.com/IndoNLP/nusax",
                    "lisensi_data": "CC-BY-SA", "target": "lang",
                    "split": {k: int(v) for k, v in df["split"].value_counts().items()},
                    "metode_split": "per ID unik, seed 42 (identik dengan UTS)",
                    "baris_dikeluarkan": [{"id": int(r.id), "lang": r.lang, "split": r.split,
                                           "alasan": "galat sumber '#ERROR!' (bukan kalimat bahasa)"}
                                          for r in df[df.galat_sumber].itertuples()],
                    "n_train_dipakai": int(len(tr))},
        "preprocessing": {"versi": versi_terpilih, "fungsi": "src/common.py::preprocess",
                          "kandidat": list(KANDIDAT_VERSI), "pembanding_sebelum_perbaikan": "v1"},
        "vectorizer": {k: (list(v) if isinstance(v, tuple) else v) for k, v in VEC_PARAMS.items()},
        "n_fitur": int(Xtr.shape[1]),
        "model_terpilih": {"jenis": nama_model[pemenang], "berkas": f"{DIR_MODEL}/model.joblib",
                           "C": float(terbaik[pemenang]["C"])},
        "baseline": {"jenis": nama_model["lr"], "C": float(terbaik["lr"]["C"]),
                     "berkas": f"{DIR_MODEL}/model_baseline_lr.joblib"},
        "pembanding": {"jenis": nama_model["svc"], "C": float(terbaik["svc"]["C"]),
                       "berkas": f"{DIR_MODEL}/model_pembanding_svc.joblib"},
        "aturan_seleksi": "urut: macro-F1 validation penuh, rata-rata macro-F1 validation dipotong 3 & 5 kata, "
                          "C terkecil; seri antar-model -> Logistic Regression; model akhir dilatih pada train saja",
        "grid_C": GRID_C,
        "skor_validasi_terpilih": {k: round(float(terbaik[pemenang][k]), 4)
                                   for k in ("f1_val", "f1_val_3kata", "f1_val_5kata")},
        "test_digunakan_untuk_seleksi": False,
        "lingkungan": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                       "pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
                       "joblib": joblib.__version__},
    }
    umum = {k: config.pop(k) for k in ("seed", "dataset", "lingkungan")}
    cfg = baca_config()
    cfg.update(umum)
    cfg.setdefault("model", {})["v1.0"] = config
    cfg.setdefault("versi_aktif", "v1.0")
    simpan_config(cfg)
    print(f"\nSelesai dalam {time.time() - t0:.1f} dtk. Model terpilih: {cfg['model']['v1.0']['model_terpilih']}")


if __name__ == "__main__":
    main()
