"""Aplikasi ONLINE (lokal): identifikasi bahasa Bali, Jawa, Sunda, dan Indonesia.

Jalankan dari akar repositori:  streamlit run app.py
Aplikasi hanya MEMUAT model hasil tahap offline (models/<versi>/), tidak melatih ulang.
"""
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from online import PredictorBahasa  # noqa: E402

LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "log_demo.csv")
CONTOH = {"Bali": "Tiang jagi ka pasar mablanja sayur",
          "Sunda": "Hatur nuhun parantos ngabantosan abdi",
          "Pendek (sulit)": "Apa kabar"}
NAMA = {"ban": "Bali", "jav": "Jawa", "sun": "Sunda", "ind": "Indonesia"}

st.set_page_config(page_title="Identifikasi Bahasa Daerah", layout="centered")


@st.cache_resource
def muat_model():
    return PredictorBahasa(log_path=LOG_PATH)


pred = muat_model()


def isi_contoh(teks):
    st.session_state["teks"] = teks
    st.session_state.pop("hasil", None)
    st.session_state.pop("umpan_selesai", None)


st.title("Identifikasi Bahasa Daerah")
st.caption("Bali · Jawa · Sunda · Indonesia — model Logistic Regression + TF-IDF karakter n-gram")

with st.sidebar:
    st.subheader("Tentang model")
    st.write(f"**Versi model:** {pred.versi}")
    st.write(f"**Ambang keyakinan:** {pred.ambang:.2f}")
    st.write("Di bawah ambang, aplikasi menjawab *tidak yakin* alih-alih menebak.")
    st.subheader("Privasi")
    st.write("Teks Anda **tidak disimpan**. Log hanya mencatat panjang teks, label, keyakinan, "
             "waktu respons, dan umpan balik.")
    if os.path.exists(LOG_PATH):
        st.caption(f"Baris log tercatat: {len(pd.read_csv(LOG_PATH))}")

st.write("Contoh input:")
kolom = st.columns(len(CONTOH))
for k, (nama, teks) in zip(kolom, CONTOH.items()):
    k.button(nama, key=f"contoh_{nama}", on_click=isi_contoh, args=(teks,), use_container_width=True)

teks = st.text_area("Ketik teks:", key="teks", height=110, max_chars=1000,
                    placeholder="Contoh: Tiang jagi ka pasar mablanja sayur")

if st.button("Identifikasi", type="primary", key="btn_identifikasi"):
    hasil = pred.prediksi(teks)
    pred.catat_prediksi(hasil)
    st.session_state["hasil"] = hasil
    st.session_state.pop("umpan_selesai", None)

hasil = st.session_state.get("hasil")
if hasil:
    if hasil["status"] == "ditolak":
        st.warning(hasil["pesan"])
    else:
        if hasil["status"] == "yakin":
            st.success(f"**{hasil['nama']}** — keyakinan {hasil['keyakinan']:.0%}")
        else:
            st.info(f"**Tidak yakin.** Dugaan terbaik: Bahasa {NAMA[hasil['label']]} "
                    f"({hasil['keyakinan']:.0%}), di bawah ambang {hasil['ambang']:.0%}.")
        for w in hasil["peringatan"]:
            st.warning(w)
        st.write("Probabilitas tiap bahasa:")
        for kode, p in hasil["probabilitas"].items():
            st.progress(p, text=f"{NAMA[kode]}: {p:.0%}")
        st.caption(f"Waktu respons: {hasil['waktu_ms']:.1f} ms · versi model {hasil['versi_model']}")

        st.divider()
        if st.session_state.get("umpan_selesai"):
            st.success("Terima kasih, umpan balik tercatat.")
        else:
            st.write("Apakah hasil ini benar?")
            c1, c2 = st.columns(2)
            if c1.button("Benar", key="btn_benar", use_container_width=True):
                pred.catat_umpan_balik(hasil, benar=True)
                st.session_state["umpan_selesai"] = True
                st.rerun()
            if c2.button("Salah", key="btn_salah", use_container_width=True):
                st.session_state["koreksi"] = True
            if st.session_state.get("koreksi"):
                benar = st.selectbox("Bahasa yang benar:", list(NAMA), format_func=lambda k: NAMA[k], key="label_koreksi")
                if st.button("Kirim koreksi", key="btn_kirim"):
                    pred.catat_umpan_balik(hasil, benar=False, label_koreksi=benar)
                    st.session_state["umpan_selesai"] = True
                    st.session_state["koreksi"] = False
                    st.rerun()
