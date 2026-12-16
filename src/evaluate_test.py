"""Evaluasi pada data TEST untuk satu versi model.

Jalankan:  python src/evaluate_test.py v1.0
Model sudah dikunci sebelum skrip ini dijalankan; skrip ini tidak mengubah model
dan tidak dipakai untuk memilih apa pun. Menghasilkan, di results/<versi>/:
  hasil_evaluasi.csv, per_kelas.csv, kesalahan.csv, confusion_matrix.png
dan menambahkan baris ringkas ke results/hasil_evaluasi.csv (semua versi).
"""
import os
import sys
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from common import SEED, baca_config, potong_kata, preprocess  # noqa: E402

KELAS = ["ban", "jav", "sun", "ind"]
KONDISI = {"penuh": None, "8 kata": 8, "5 kata": 5, "3 kata": 3}


def muat_model(versi):
    cfg = baca_config()["model"][versi]
    d = f"models/{versi}"
    vec = joblib.load(f"{d}/tfidf.joblib")
    return cfg, vec, {"baseline": joblib.load(f"{d}/model_baseline_lr.joblib"),
                      "pembanding": joblib.load(f"{d}/model_pembanding_svc.joblib")}


def bootstrap_ci(y, p, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    nilai = [f1_score(y[i], p[i], average="macro") for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return float(np.percentile(nilai, 2.5)), float(np.percentile(nilai, 97.5))


def gambar_confusion(cm_list, judul_list, berkas):
    fig, axes = plt.subplots(1, len(cm_list), figsize=(3.6 * len(cm_list), 3.4), dpi=200)
    for ax, cm, judul in zip(np.atleast_1d(axes), cm_list, judul_list):
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
        for i in range(4):
            for j in range(4):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=10,
                        color="white" if cm[i, j] > cm.max() * 0.55 else "#0b0b0b")
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(KELAS); ax.set_yticklabels(KELAS)
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya"); ax.set_title(judul, fontsize=10, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(); fig.savefig(berkas); plt.close(fig)


def main(versi):
    cfg, vec, modelmap = muat_model(versi)
    prep = cfg["preprocessing"]["versi"]
    df = pd.read_csv("data/data_bersih.csv")
    te = df[(df.split == "test") & (~df.galat_sumber)].reset_index(drop=True)
    assert len(te) == 400
    out_dir = f"results/{versi}"
    os.makedirs(out_dir, exist_ok=True)

    baris, kelas_baris, salah, cms = [], [], [], {}
    for nama_model, model in modelmap.items():
        for kond, k in KONDISI.items():
            teks = [t if k is None else potong_kata(t, k) for t in te["text"]]
            X = vec.transform([preprocess(t, prep) for t in teks])
            pred = model.predict(X)
            y = te["lang"].values
            lo, hi = bootstrap_ci(y, pred)
            baris.append({"versi_model": versi, "model": nama_model, "kondisi": kond,
                          "macro_f1": f1_score(y, pred, average="macro"), "f1_ci95_bawah": lo,
                          "f1_ci95_atas": hi, "akurasi": accuracy_score(y, pred),
                          "jumlah_salah": int((pred != y).sum()), "n": len(y)})
            if kond in ("penuh", "3 kata"):
                p, r, f, s = precision_recall_fscore_support(y, pred, labels=KELAS, zero_division=0)
                for i, kl in enumerate(KELAS):
                    kelas_baris.append({"versi_model": versi, "model": nama_model, "kondisi": kond, "kelas": kl,
                                        "precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])})
                cms[(nama_model, kond)] = confusion_matrix(y, pred, labels=KELAS)
            if kond in ("penuh", "5 kata", "3 kata") and nama_model == "baseline":
                prob = model.predict_proba(X)
                for i in np.where(pred != y)[0]:
                    salah.append({"versi_model": versi, "kondisi": kond, "id": int(te.id[i]), "bahasa_asli": y[i],
                                  "prediksi": pred[i], "keyakinan": round(float(prob[i].max()), 3),
                                  "teks": teks[i]})

    # waktu respons satu teks (preprocess + transform + predict_proba), 400 teks penuh
    model = modelmap["baseline"]
    waktu = []
    for t in te["text"]:
        t0 = time.perf_counter()
        model.predict_proba(vec.transform([preprocess(t, prep)]))
        waktu.append((time.perf_counter() - t0) * 1000)
    ukuran_kb = round(sum(os.path.getsize(f"models/{versi}/{f}") for f in ("tfidf.joblib", "model.joblib")) / 1024)
    waktu_info = {"waktu_respons_ms_median": round(float(np.median(waktu)), 2),
                  "waktu_respons_ms_p95": round(float(np.percentile(waktu, 95)), 2), "ukuran_model_kb": ukuran_kb}

    hasil = pd.DataFrame(baris)
    for kolom, v in waktu_info.items():
        hasil[kolom] = v
    hasil.to_csv(f"{out_dir}/hasil_evaluasi.csv", index=False)
    pd.DataFrame(kelas_baris).to_csv(f"{out_dir}/per_kelas.csv", index=False)
    pd.DataFrame(salah).to_csv(f"{out_dir}/kesalahan.csv", index=False)
    gambar_confusion([cms[("baseline", "penuh")], cms[("baseline", "3 kata")]],
                     [f"{versi} · Logistic Regression · teks penuh", f"{versi} · Logistic Regression · 3 kata"],
                     f"{out_dir}/confusion_matrix.png")

    # ringkasan lintas versi
    ringkas_path = "results/hasil_evaluasi.csv"
    lama = pd.read_csv(ringkas_path) if os.path.exists(ringkas_path) else pd.DataFrame()
    if len(lama):
        lama = lama[lama.versi_model != versi]
    pd.concat([lama, hasil], ignore_index=True).to_csv(ringkas_path, index=False)

    pd.set_option("display.width", 220)
    print(hasil.round(4).to_string(index=False))
    print("\nPer kelas:\n", pd.DataFrame(kelas_baris).round(3).to_string(index=False))
    print(f"\nKesalahan (LR): {len(salah)} baris:\n", pd.DataFrame(salah).to_string(index=False, max_colwidth=70))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v1.0")
