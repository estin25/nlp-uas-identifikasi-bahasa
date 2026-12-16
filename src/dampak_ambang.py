"""Dampak ambang keyakinan: SEBELUM (selalu menjawab) vs SESUDAH (menjawab 'tidak yakin' bila
keyakinan < ambang). Ambang ditetapkan dari VALIDATION (kalibrasi_ambang.py); skrip ini hanya
MELAPORKAN dampaknya pada TEST dan pada data uji baru (data/uji_baru.csv).

Jalankan:  python src/dampak_ambang.py v1.0
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import baca_config, potong_kata, preprocess  # noqa: E402


def main(versi):
    cfg = baca_config()["model"][versi]
    tau = float(cfg["ambang_keyakinan"]["nilai"])
    prep = cfg["preprocessing"]["versi"]
    d = f"models/{versi}"
    vec, model = joblib.load(f"{d}/tfidf.joblib"), joblib.load(f"{d}/model.joblib")
    out = f"results/{versi}"
    os.makedirs(out, exist_ok=True)

    def prediksi(teks_list):
        p = model.predict_proba(vec.transform([preprocess(t, prep) for t in teks_list]))
        return model.classes_[p.argmax(1)], p.max(1)

    # ---- TEST (pelaporan saja) ---------------------------------------------------------
    df = pd.read_csv("data/data_bersih.csv")
    te = df[(df.split == "test") & (~df.galat_sumber)].reset_index(drop=True)
    baris = []
    for nama, k in (("penuh", None), ("8 kata", 8), ("5 kata", 5), ("3 kata", 3)):
        teks = [t if k is None else potong_kata(t, k) for t in te["text"]]
        pred, konf = prediksi(teks)
        benar = pred == te["lang"].values
        dijawab = konf >= tau
        baris.append({"versi_model": versi, "kondisi": nama, "ambang": tau, "n": len(te),
                      "akurasi_sebelum": benar.mean(),
                      "cakupan_sesudah": dijawab.mean(),
                      "akurasi_dijawab_sesudah": benar[dijawab].mean(),
                      "tidak_yakin": int((~dijawab).sum()),
                      "salah_dicegah": int((~benar & ~dijawab).sum()),
                      "benar_ikut_tidak_dijawab": int((benar & ~dijawab).sum()),
                      "salah_tetap_lolos": int((~benar & dijawab).sum())})
    dampak = pd.DataFrame(baris)
    dampak.to_csv(f"{out}/dampak_ambang_test.csv", index=False)
    pd.set_option("display.width", 220)
    print("Dampak ambang pada TEST (pelaporan):\n", dampak.round(4).to_string(index=False))

    # ---- Data uji baru -----------------------------------------------------------------
    ub = pd.read_csv("data/uji_baru.csv")
    pred, konf = prediksi(list(ub["text"]))
    ub["prediksi"], ub["keyakinan"] = pred, konf.round(3)
    ub["benar"] = ub["prediksi"] == ub["lang"]
    ub["status"] = np.where(konf >= tau, "yakin", "ragu")
    ub.drop(columns="catatan").to_csv(f"{out}/uji_baru.csv", index=False)
    print("\nUji baru (24 kalimat): akurasi %.3f | dijawab %d | salah %d" %
          (ub.benar.mean(), (ub.status == "yakin").sum(), (~ub.benar).sum()))
    print(ub.groupby("lang").benar.mean().round(2).to_dict())
    print(ub[~ub.benar | (ub.status == "ragu")][["id", "lang", "text", "prediksi", "keyakinan", "status"]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v1.0")
