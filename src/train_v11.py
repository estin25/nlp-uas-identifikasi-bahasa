"""Perbaikan offline v1.1: ketahanan pada TEKS PENDEK (siklus umpan balik -> perbaikan).

Kelemahan yang diperbaiki: model v1.0 turun ke macro-F1 ~0,86 (3 kata) dan ~0,92 (5 kata)
pada validation (terdeteksi pada hari 1, sebelum evaluasi test).
Perbaikan: augmentasi data latih dengan JENDELA KATA ACAK (2-8 kata) dari kalimat TRAIN
(bukan prefiks, agar berbeda dari protokol uji yang memotong kata-kata pertama).

ATURAN PENERIMAAN (ditetapkan sebelum eksperimen dijalankan):
  1. Seleksi konfigurasi HANYA dengan 5-fold GroupKFold (grup = ID) pada TRAIN:
     pilih skor teks pendek tertinggi (rata-rata macro-F1 prefiks 3 & 5 kata) dengan syarat
     macro-F1 teks penuh >= nilai v1.0 - 0,003.
  2. Konfirmasi pada VALIDATION: v1.1 diterima bila skor teks pendek naik >= 0,02 DAN macro-F1
     validation penuh >= nilai v1.0 - 0,005 (maksimal 2 teks lebih buruk dari 400).
  3. Data TEST tidak dipakai sama sekali di skrip ini.
  Bila aturan 2 tidak terpenuhi, v1.0 dipertahankan dan hasil negatif dilaporkan.

Jalankan: python src/train_v11.py
"""
import itertools
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(__file__))
from common import SEED, baca_config, potong_kata, preprocess, simpan_config  # noqa: E402

PREP = "v3"
DIR_MODEL = "models/v1.1"
N_AUG_MAKS = 4
GRID = {"n_aug": [0, 2, 4], "ngram": [(1, 4), (1, 5)], "C": [10, 30]}
TOL_PENUH_CV, TOL_PENUH_VAL, NAIK_MIN_VAL = 0.003, 0.005, 0.02


def jendela_acak(teks, rng):
    kata = str(teks).split()
    panjang = int(min(len(kata), rng.integers(2, 9)))
    mulai = int(rng.integers(0, len(kata) - panjang + 1))
    return " ".join(kata[mulai:mulai + panjang])


def augmentasi(df, rng, n):
    """n jendela acak per kalimat latih -> (teks bersih, label). Dari data latih saja."""
    teks, label = [], []
    for t, y in zip(df["text"], df["lang"]):
        for _ in range(n):
            teks.append(preprocess(jendela_acak(t, rng), PREP))
            label.append(y)
    return teks, label


def f1(y, p):
    return f1_score(y, p, average="macro")


def evaluasi(vec, model, df):
    """macro-F1 penuh, prefiks 3 kata, prefiks 5 kata pada df (butuh kolom text, text_clean, lang)."""
    y = df["lang"].values
    r = {"f1_penuh": f1(y, model.predict(vec.transform(df["text_clean"])))}
    for k in (3, 5):
        tek = [preprocess(potong_kata(t, k), PREP) for t in df["text"]]
        r[f"f1_{k}kata"] = f1(y, model.predict(vec.transform(tek)))
    r["f1_pendek"] = (r["f1_3kata"] + r["f1_5kata"]) / 2
    return r


def latih(train_df, n_aug, ngram, C, seed):
    rng = np.random.default_rng(seed)
    teks, label = list(train_df["text_clean"]), list(train_df["lang"])
    if n_aug:
        at, al = augmentasi(train_df, rng, n_aug)
        teks, label = teks + at, label + al
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, min_df=2, sublinear_tf=True,
                          norm="l2", lowercase=False)
    X = vec.fit_transform(teks)  # fit hanya pada data latih (asli + jendela dari data latih)
    model = LogisticRegression(C=C, max_iter=2000, random_state=SEED).fit(X, label)
    return vec, model, len(teks)


def main():
    t0 = time.time()
    df = pd.read_csv("data/data_bersih.csv")
    df = df[~df.galat_sumber].copy()
    df["text_clean"] = df["text_clean"].fillna("")
    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split == "validation"].reset_index(drop=True)
    assert "test" not in set(tr.split) | set(va.split)

    # ---- 1. Cross-validation pada TRAIN (grup = ID) ----------------------------------
    gkf = GroupKFold(n_splits=5)
    baris = []
    for n_aug, ngram, C in itertools.product(GRID["n_aug"], GRID["ngram"], GRID["C"]):
        skor = []
        for f, (i_tr, i_te) in enumerate(gkf.split(tr, groups=tr["id"])):
            vec, model, _ = latih(tr.iloc[i_tr], n_aug, ngram, C, SEED + f)
            skor.append(evaluasi(vec, model, tr.iloc[i_te]))
        rata = pd.DataFrame(skor).mean().to_dict()
        baris.append({"n_aug": n_aug, "ngram": str(ngram), "C": C, **rata})
        print(f"CV n_aug={n_aug} ngram={ngram} C={C}: penuh={rata['f1_penuh']:.4f} "
              f"3kata={rata['f1_3kata']:.4f} 5kata={rata['f1_5kata']:.4f} ({time.time()-t0:.0f} dtk)", flush=True)
    cv = pd.DataFrame(baris)
    acuan = cv[(cv.n_aug == 0) & (cv.ngram == "(1, 4)") & (cv.C == 10)].iloc[0]  # = konfigurasi v1.0
    layak = cv[cv.f1_penuh >= acuan.f1_penuh - TOL_PENUH_CV]
    terbaik = layak.sort_values(["f1_pendek", "f1_penuh"], ascending=False).iloc[0]
    cv["acuan_v10"] = (cv.n_aug == 0) & (cv.ngram == "(1, 4)") & (cv.C == 10)
    cv["dipilih"] = (cv.n_aug == terbaik.n_aug) & (cv.ngram == terbaik.ngram) & (cv.C == terbaik.C)
    os.makedirs("results", exist_ok=True)
    cv.to_csv("results/cv_v11_train.csv", index=False)
    print("\nKonfigurasi terpilih (CV train):", dict(terbaik[["n_aug", "ngram", "C"]]))

    # ---- 2. Konfirmasi pada VALIDATION ----------------------------------------------
    n_aug, ngram, C = int(terbaik.n_aug), eval(terbaik.ngram), float(terbaik.C)
    vec0, m0 = joblib.load("models/v1.0/tfidf.joblib"), joblib.load("models/v1.0/model.joblib")
    v10 = evaluasi(vec0, m0, va)
    vec1, m1, n_latih = latih(tr, n_aug, ngram, C, SEED)
    v11 = evaluasi(vec1, m1, va)
    naik = v11["f1_pendek"] - v10["f1_pendek"]
    turun_penuh = v10["f1_penuh"] - v11["f1_penuh"]
    diterima = (naik >= NAIK_MIN_VAL) and (turun_penuh <= TOL_PENUH_VAL)
    konfirmasi = pd.DataFrame([{"versi": "v1.0", **v10}, {"versi": "v1.1", **v11}])
    konfirmasi.to_csv("results/konfirmasi_v11_validasi.csv", index=False)
    print("\nValidation:\n", konfirmasi.round(4).to_string(index=False))
    print(f"Kenaikan skor teks pendek: {naik:+.4f} (min {NAIK_MIN_VAL}); penurunan penuh: {turun_penuh:+.4f} "
          f"(maks {TOL_PENUH_VAL}) -> DITERIMA: {diterima}")
    if not diterima:
        print("Aturan penerimaan tidak terpenuhi; v1.0 dipertahankan.")
        cfg = baca_config()
        cfg.setdefault("eksperimen_ditolak", {})["v1.1"] = {
            "gagasan": "augmentasi jendela kata acak + n-gram karakter 1-5 untuk teks pendek",
            "konfigurasi_terpilih_cv": {"n_aug": n_aug, "ngram": list(ngram), "C": C},
            "cv_train_5fold": {"v1.0_config": {k: round(float(acuan[k]), 4) for k in ("f1_penuh", "f1_3kata", "f1_5kata")},
                               "v1.1_config": {k: round(float(terbaik[k]), 4) for k in ("f1_penuh", "f1_3kata", "f1_5kata")}},
            "validation": {"v1.0": {k: round(float(v), 4) for k, v in v10.items()},
                           "v1.1": {k: round(float(v), 4) for k, v in v11.items()}},
            "aturan": {"naik_min_skor_pendek": NAIK_MIN_VAL, "turun_maks_f1_penuh": TOL_PENUH_VAL},
            "hasil": {"naik_skor_pendek": round(float(naik), 4), "turun_f1_penuh": round(float(turun_penuh), 4)},
            "keputusan": "ditolak oleh aturan penerimaan; v1.0 tetap aktif",
            "catatan": "skor validation v1.0 (1,000) optimistik karena v1.0 dipilih memakai validation yang sama; "
                       "perlu data uji baru yang lebih besar untuk menilai v1.1 secara adil",
            "test_digunakan": False}
        simpan_config(cfg)
        return

    # ---- 3. Simpan v1.1 (komponen belajar hanya dari train) -------------------------
    os.makedirs(DIR_MODEL, exist_ok=True)
    svc = LinearSVC(C=1, max_iter=20000, dual="auto", random_state=SEED)
    rng = np.random.default_rng(SEED)
    at, al = augmentasi(tr, rng, n_aug)
    svc.fit(vec1.transform(list(tr["text_clean"]) + at), list(tr["lang"]) + al)  # vectorizer sama
    joblib.dump(vec1, f"{DIR_MODEL}/tfidf.joblib")
    joblib.dump(m1, f"{DIR_MODEL}/model.joblib")
    joblib.dump(m1, f"{DIR_MODEL}/model_baseline_lr.joblib")
    joblib.dump(svc, f"{DIR_MODEL}/model_pembanding_svc.joblib")
    import shutil
    shutil.copy("models/v1.0/label_map.json", f"{DIR_MODEL}/label_map.json")

    cfg = baca_config()
    cfg["model"]["v1.1"] = {
        "versi_model": "v1.1", "perubahan_dari": "v1.0",
        "alasan": "ketahanan teks pendek (3-5 kata); kelemahan v1.0 terdeteksi di validation sebelum evaluasi test",
        "preprocessing": {"versi": PREP, "fungsi": "src/common.py::preprocess"},
        "augmentasi": {"jenis": "jendela kata acak 2-8 kata dari kalimat train", "n_per_kalimat": n_aug,
                       "seed": SEED, "n_latih_total": int(n_latih)},
        "vectorizer": {"analyzer": "char_wb", "ngram_range": list(ngram), "min_df": 2, "sublinear_tf": True,
                       "norm": "l2", "lowercase": False},
        "n_fitur": int(len(vec1.get_feature_names_out())),
        "model_terpilih": {"jenis": "Logistic Regression", "berkas": f"{DIR_MODEL}/model.joblib", "C": C},
        "baseline": {"jenis": "Logistic Regression", "C": C, "berkas": f"{DIR_MODEL}/model_baseline_lr.joblib"},
        "pembanding": {"jenis": "LinearSVC", "C": 1.0, "berkas": f"{DIR_MODEL}/model_pembanding_svc.joblib"},
        "aturan_penerimaan": {"seleksi": "5-fold GroupKFold(ID) pada train; skor teks pendek tertinggi dgn "
                                         f"F1 penuh >= v1.0 - {TOL_PENUH_CV}",
                              "konfirmasi": f"validation: skor pendek naik >= {NAIK_MIN_VAL} dan F1 penuh turun <= {TOL_PENUH_VAL}"},
        "skor_validasi": {k: round(float(v), 4) for k, v in v11.items()},
        "skor_validasi_v1.0": {k: round(float(v), 4) for k, v in v10.items()},
        "test_digunakan_untuk_seleksi": False,
    }
    cfg["versi_aktif"] = "v1.1"
    simpan_config(cfg)
    print(f"\nSelesai dalam {time.time()-t0:.0f} dtk. v1.1 disimpan dan menjadi versi aktif.")


if __name__ == "__main__":
    main()
