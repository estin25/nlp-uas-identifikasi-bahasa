"""Kalibrasi AMBANG KEYAKINAN untuk satu versi model — memakai VALIDATION saja.

Jalankan:  python src/kalibrasi_ambang.py v1.0

Latar belakang (umpan balik dari evaluasi dan demo): pada teks pendek, model tetap
memberi label dengan percaya diri yang rendah ketika salah. Ambang membuat aplikasi
menjawab "tidak yakin" alih-alih menebak.

ATURAN (ditetapkan sebelum dijalankan): ambang = nilai TERKECIL dalam {0,40; 0,45; ...; 0,90}
sehingga akurasi pada prediksi yang dijawab (selective accuracy) >= 0,95 untuk gabungan
validation teks pendek (prefiks 3 dan 5 kata). Bila tidak ada, dipakai 0,90.
Data TEST tidak dipakai di sini; dampaknya pada test hanya DILAPORKAN oleh dampak_ambang.py.
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import baca_config, potong_kata, preprocess, simpan_config  # noqa: E402

TARGET = 0.95
GRID = [round(x, 2) for x in np.arange(0.40, 0.901, 0.05)]


def prob_dan_benar(vec, model, df, prep, k):
    teks = [preprocess(t if k is None else potong_kata(t, k), prep) for t in df["text"]]
    p = model.predict_proba(vec.transform(teks))
    pred = model.classes_[p.argmax(1)]
    return p.max(1), pred == df["lang"].values


def main(versi):
    cfg = baca_config()
    e = cfg["model"][versi]
    d = f"models/{versi}"
    vec, model = joblib.load(f"{d}/tfidf.joblib"), joblib.load(f"{d}/model.joblib")
    prep = e["preprocessing"]["versi"]
    df = pd.read_csv("data/data_bersih.csv")
    va = df[(df.split == "validation") & (~df.galat_sumber)].reset_index(drop=True)

    konf, benar = {}, {}
    for nama, k in (("penuh", None), ("5 kata", 5), ("3 kata", 3)):
        konf[nama], benar[nama] = prob_dan_benar(vec, model, va, prep, k)
    pendek_k = np.concatenate([konf["5 kata"], konf["3 kata"]])
    pendek_b = np.concatenate([benar["5 kata"], benar["3 kata"]])

    baris = []
    for tau in GRID:
        m = pendek_k >= tau
        mp = konf["penuh"] >= tau
        baris.append({"ambang": tau,
                      "akurasi_dijawab_pendek": float(pendek_b[m].mean()) if m.any() else np.nan,
                      "cakupan_pendek": float(m.mean()),
                      "akurasi_dijawab_penuh": float(benar["penuh"][mp].mean()) if mp.any() else np.nan,
                      "cakupan_penuh": float(mp.mean())})
    tab = pd.DataFrame(baris)
    layak = tab[tab.akurasi_dijawab_pendek >= TARGET]
    tau = float(layak.ambang.min()) if len(layak) else 0.90
    tab["dipilih"] = tab.ambang == tau
    os.makedirs(f"results/{versi}", exist_ok=True)
    tab.to_csv(f"results/{versi}/kalibrasi_ambang_validasi.csv", index=False)
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string(index=False))
    print(f"\nAmbang terpilih untuk {versi}: {tau}")

    baris_t = tab[tab.ambang == tau].iloc[0]
    e["ambang_keyakinan"] = {
        "nilai": tau,
        "aturan": f"ambang terkecil dengan akurasi-dijawab >= {TARGET} pada validation teks pendek (3 & 5 kata)",
        "validation": {k: round(float(v), 4) for k, v in baris_t.items() if k not in ("ambang", "dipilih")},
        "test_digunakan": False,
    }
    simpan_config(cfg)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v1.0")
