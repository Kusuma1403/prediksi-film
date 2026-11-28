"""Aplikasi prediksi kesuksesan komersial dan revenue film (Random Forest hasil tuning dari notebook)."""
from datetime import date
from pathlib import Path

import joblib
import sklearn
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prediksi import peringatan, prediksi

st.set_page_config(page_title="Prediksi Film: Sukses dan Revenue", page_icon="🎬", layout="wide")

BERKAS_MODEL = Path(__file__).with_name("model_film.joblib")


@st.cache_resource(show_spinner="Memuat model…")
def muat_model():
    return joblib.load(BERKAS_MODEL)


def usd(x):
    if x >= 1e9:
        return f"US$ {x / 1e9:,.2f} miliar"
    return f"US$ {x / 1e6:,.1f} juta"

@st.cache_data
def ci_r2(prediksi, aktual, n=1000, seed=42):
    P = np.log1p(np.array(prediksi))
    A = np.log1p(np.array(aktual))
    rng = np.random.default_rng(seed)
    k = len(A)

    def r2(a, p):
        return 1 - ((a - p) ** 2).sum() / ((a - a.mean()) ** 2).sum()

    hasil = [r2(A[i], P[i]) for i in (rng.integers(0, k, k) for _ in range(n))]
    return np.percentile(hasil, [2.5, 97.5])


def tampil_tentang_model(b):
    c, g = b["ringkas_uji"]["cls"], b["ringkas_uji"]["reg"]
    n_uji = b["ringkas_uji"]["n_uji"]
    n_gagal = round(b["ringkas_uji"]["proporsi_gagal_uji"] * n_uji)

    st.subheader("Seberapa akurat model ini?")
    st.caption(f"Hasil pada {n_uji} film data uji yang belum pernah dilihat model.")

    st.markdown("**Klasifikasi: sukses atau gagal**")
    k = st.columns(4)
    k[0].metric("F1 kelas gagal", f"{c['f1_gagal']:.3f}")
    k[1].metric("ROC-AUC", f"{c['roc_auc']:.3f}")
    k[2].metric("Recall gagal", f"{c['recall_gagal']:.1%}")
    k[3].metric("Precision gagal", f"{c['precision_gagal']:.1%}")

    st.markdown("**Regresi: perkiraan revenue**")
    r = st.columns(4)
    r[0].metric("R² log", f"{g['r2']:.3f}")
    r[1].metric("RMSE (skala log)", f"{g['rmse']:.3f}")
    r[2].metric("Dalam 2× aktual", f"{g['dalam_2x']:.1%}")
    r[3].metric("Kesalahan khas", f"{g['kesalahan_khas_x']:.1f}×")

    if "uji_reg" in b:
        lo, hi = ci_r2(tuple(b["uji_reg"]["prediksi"]), tuple(b["uji_reg"]["aktual"]))
        st.markdown(f"Interval kepercayaan 95% (bootstrap 1.000× pada data uji) untuk R² log adalah "
                    f"**{lo:.3f}–{hi:.3f}**.".replace(".", ","))

    st.subheader("Cara kerja")
    st.markdown(f"""
1. Film yang Anda isi diubah menjadi fitur: {len(b['fitur_cls'])} fitur untuk klasifikasi dan {len(b['fitur_reg'])} fitur untuk regresi
   (budget, durasi, tanggal rilis, genre, bahasa, negara, studio).
2. Model klasifikasi (Random Forest) memberi skor peluang gagal. Film ditandai berisiko gagal bila skor melewati ambang (default 0,50).
3. Model regresi (Random Forest) memprediksi revenue di skala log, lalu dikembalikan ke dolar.
4. Rentang revenue dihitung dari galat di data uji: prediksi dibagi persentil rasio prediksi ÷ aktual.
   Rentang 50% memakai persentil 25–75, rentang 80% memakai persentil 10–90.
""")

    st.subheader("Keterbatasan")
    st.markdown(f"""
- Data: 806 film TMDb (2015–2024). Film gagal di data uji hanya {n_gagal}, jadi skor klasifikasi tidak stabil.
- Label "sukses" = revenue lebih besar dari budget. Pendapatan streaming dan biaya promosi tidak tercatat.
- Hanya fitur pra-rilis. Rating, jumlah vote, dan popularitas sengaja tidak dipakai.
- Rentang revenue = rentang empiris dari galat data uji, bukan interval statistik formal.
- Dua model terpisah, jadi hasilnya bisa tidak searah.
- Random Forest tidak mengekstrapolasi: di luar rentang budget dan tahun data latih, hasil tidak bisa dipercaya.
- Hasil adalah indikasi awal dan perlu validasi manual.
""")

st.title("Prediksi kesuksesan dan revenue film")
st.caption("Berdasarkan karakteristik yang sudah diketahui sebelum film tayang. "
           "Model: Random Forest hasil tuning, dilatih pada 644 film TMDb (2015–2024).")

if not BERKAS_MODEL.exists():
    st.error("Berkas `model_film.joblib` belum ada di folder aplikasi.")
    st.markdown("Jalankan `sel_ekspor_notebook.py` sebagai sel terakhir di notebook, "
                "unduh `model_film.joblib`, lalu letakkan di folder yang sama dengan `app.py`.")
    st.stop()

b = muat_model()
if b.get("versi_sklearn") != sklearn.__version__:
    st.warning(f"Model dibuat dengan scikit-learn {b.get('versi_sklearn')}, sedangkan di sini "
               f"{sklearn.__version__}. Pasang versi yang sama: `pip install scikit-learn=={b.get('versi_sklearn')}`.")

tab_prediksi, tab_model = st.tabs(["Prediksi film", "Tentang model"])

with tab_model:
    tampil_tentang_model(b)

with tab_prediksi:
    r = b["rentang"]
    with st.form("formulir"):
        st.subheader("Data film")
        judul = st.text_input("Judul film (opsional)", "", placeholder="mis. Thor: Ragnarok",
                          help="Hanya Judul Film. Judul tidak memengaruhi prediksi.")
        k1, k2, k3 = st.columns(3)
        budget_juta = k1.number_input("Budget (juta US$)", min_value=0.01, max_value=1000.0, value=50.0, step=5.0,
                                    help=f"Rentang data latih: US$ {r['budget'][0]/1e6:,.2f} juta sampai US$ {r['budget'][1]/1e6:,.0f} juta.")
        durasi = k2.number_input("Durasi (menit)", min_value=30, max_value=300, value=110, step=1,
                                help=f"Rentang data latih: {r['durasi'][0]}–{r['durasi'][1]} menit.")
        tanggal = k3.date_input("Tanggal rilis", value=date(2024, 7, 1),
                                help=f"Data latih mencakup tahun {r['tahun'][0]}–{r['tahun'][1]}.")

        genre = st.multiselect("Genre", b["genre"], default=["Action"])

        k4, k5 = st.columns(2)
        bahasa = k4.selectbox("Bahasa asli", b["opsi_bahasa"], index=0)
        negara = k5.multiselect("Negara produksi", b["opsi_negara"], default=["United States of America"],
                                help="Pilih semua negara yang ikut memproduksi. Kombinasi negara memengaruhi hasil.")

        studio_pilih = st.multiselect("Rumah produksi (pilih dari yang umum)", b["opsi_studio"])
        studio_lain = st.text_input("Rumah produksi lain (pisahkan dengan koma)", "",
                                    help="Isi bila studio tidak ada di daftar di atas.")

        aktual_juta = st.number_input("Revenue aktual (juta US$, opsional, untuk film yang sudah rilis)",
                                    min_value=0.0, value=0.0, step=10.0,
                                    help="Isi 0 bila belum rilis. Hanya dipakai untuk membandingkan dengan prediksi.")
        
        with st.expander("Pengaturan lanjutan"):
            ambang = st.slider("Ambang peluang gagal", 0.30, 0.70, float(b["ambang_default"]), 0.01,
                            help="Film ditandai gagal bila peluang gagalnya melewati ambang ini. "
                                    "Skor di notebook dihitung pada 0,50.")
        kirim = st.form_submit_button("Hitung prediksi", type="primary")

if not kirim:
    st.info("Isi data film lalu tekan **Hitung prediksi**.")
    st.stop()

studio = list(dict.fromkeys(studio_pilih + [s.strip() for s in studio_lain.split(",") if s.strip()]))
isi = {"budget": budget_juta * 1e6, "durasi": durasi, "tanggal": tanggal, "genre": genre,
       "bahasa": bahasa, "negara": negara, "studio": studio}

for pesan in peringatan(isi, b):
    st.warning(pesan)

h = prediksi(isi, b, ambang)

nama = judul.strip()
safe = nama.replace("$", r"\$")   # '$' di judul bisa dibaca sebagai rumus oleh matplotlib
st.divider()
st.header(f"Hasil prediksi: {nama}" if nama else "Hasil prediksi")
kiri, kanan = st.columns(2, gap="large")

with kiri:
    st.subheader("Kesuksesan komersial")
    if h["gagal"]:
        st.error("**Berisiko gagal** (revenue di bawah budget)")
    else:
        st.success("**Cenderung sukses** (revenue di atas budget)")
    m1, m2 = st.columns(2)
    m1.metric("Peluang gagal", f"{h['p_gagal']:.0%}")
    m2.metric("Peluang sukses", f"{h['p_sukses']:.0%}")
    st.progress(min(max(h["p_gagal"], 0.0), 1.0), text=f"Peluang gagal {h['p_gagal']:.0%} (ambang {h['ambang']:.0%})")
    u = b["ringkas_uji"]["cls"]
    st.caption(f"Sinyalnya lemah. Pada data uji, dari film yang ditandai gagal hanya sekitar "
               f"{u['precision_gagal']:.0%} yang benar-benar gagal, dan {u['recall_gagal']:.0%} film gagal berhasil "
               f"tertangkap. Sebagai pembanding, {b['ringkas_uji']['proporsi_gagal_uji']:.0%} film di data uji memang gagal.")

with kanan:
    st.subheader("Perkiraan revenue")
    st.metric("Perkiraan revenue (titik tengah)", usd(h["revenue"]))
    st.write(f"Separuh film serupa berakhir di antara **{usd(h['revenue_50'][0])}** dan **{usd(h['revenue_50'][1])}**.")
    st.write(f"Rentang 80%: {usd(h['revenue_80'][0])} sampai {usd(h['revenue_80'][1])}.")
    st.write(f"Setara sekitar **{h['rasio_budget']:.1f}×** budget.")
    g = b["ringkas_uji"]["reg"]
    st.caption(f"Kesalahan khas sekitar {g['kesalahan_khas_x']:.1f} kali lipat; hanya {g['dalam_2x']:.0%} prediksi "
               f"meleset paling banyak dua kali lipat. Angka ini perkiraan median, bukan jaminan.")
st.subheader("Aktual vs prediksi")
if "uji_reg" not in b:
    st.warning("Berkas model belum memuat data uji. Ekspor ulang dari notebook (langkah A).")
else:
    u = b["uji_reg"]
    urut = np.argsort(np.array(u["aktual"]))
    A = np.array(u["aktual"])[urut]
    P = np.array(u["prediksi"])[urut]
    x0 = h["revenue"]
    aktual_isi = aktual_juta * 1e6 if aktual_juta > 0 else None

    fig3, ax3 = plt.subplots(figsize=(9, 4.5))
    ax3.plot(A, color="#d62728", label="Aktual (data uji)")
    ax3.scatter(range(len(A)), P, s=14, color="#9aa5b1", alpha=0.7, label="Prediksi (data uji)")

    if aktual_isi:
        pos = int(np.searchsorted(A, aktual_isi))
        ax3.plot([pos, pos], [aktual_isi, x0], color="k", lw=1.5)
        ax3.plot(pos, aktual_isi, "s", color="#d62728", markersize=10, label="Aktual film ini")
        ax3.plot(pos, x0, "o", color="#0b3d6e", markersize=10, label="Prediksi film ini")
    else:
        pos = int(np.searchsorted(A, x0))
        ax3.vlines(pos, *h["revenue_80"], color="#9ecae1", lw=8, label="Rentang aktual 80%")
        ax3.vlines(pos, *h["revenue_50"], color="#2b7bba", lw=8, label="Rentang aktual 50%")
        ax3.plot(pos, x0, "o", color="#0b3d6e", markersize=10, label="Prediksi film ini")

    ax3.set_yscale("log")
    ax3.set_xlabel("Film uji (urut dari revenue aktual terkecil)")
    ax3.set_ylabel("Revenue (US$)")
    ax3.legend(fontsize=8)
    
    if nama:
        ax3.set_title(safe, fontsize=11)
    
    fig3.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

    if aktual_isi:
        rasio = x0 / aktual_isi
        arah = "terlalu tinggi" if rasio > 1 else "terlalu rendah"
        st.caption(f"Prediksi {usd(x0)} vs aktual {usd(aktual_isi)}: meleset {max(rasio, 1/rasio):.1f}× ({arah}).")
    else:
        st.caption("Aktual belum diketahui. Batang biru = tempat aktual kemungkinan jatuh, "
                   "dari sebaran galat model di data uji.")

st.subheader("Rentang perkiraan revenue")
fig, ax = plt.subplots(figsize=(9, 2.6))
lo80, hi80 = h["revenue_80"]
lo50, hi50 = h["revenue_50"]
ax.barh(0, hi80 - lo80, left=lo80, height=0.5, color="#cfe3f5", label="Rentang 80%")
ax.barh(0, hi50 - lo50, left=lo50, height=0.5, color="#6aa9dd", label="Rentang 50%")
ax.plot(h["revenue"], 0, "o", color="#0b3d6e", markersize=9, label="Perkiraan (titik tengah)")
ax.axvline(isi["budget"], color="#d62728", linestyle="--", label="Budget")
ax.set_xscale("log")
ax.set_yticks([])
ax.set_xlabel("Revenue (US$, skala log)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=4, frameon=False)

if nama:
    ax.set_title(safe, fontsize=11)

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.caption("Garis merah = budget. Bila garis ada di dalam rentang biru, "
           "peluang film rugi tidak bisa diabaikan.")

st.info("Dua hasil ini berasal dari dua model terpisah. Model kesuksesan tidak memakai perkiraan revenue, "
        "jadi keduanya bisa terlihat tidak searah, terutama bila perkiraan revenue dekat dengan budget.")

with st.expander("Tentang model dan keterbatasan"):
    c, g = b["ringkas_uji"]["cls"], b["ringkas_uji"]["reg"]
    st.markdown(f"""
- **Fitur yang dipakai:** budget, tahun rilis, genre, bahasa, negara, studio, dan durasi. Rating, jumlah vote, dan popularitas
  sengaja tidak dipakai karena baru ada setelah film tayang.
- **Klasifikasi** (8 fitur): F1 kelas gagal {c['f1_gagal']:.3f}, recall {c['recall_gagal']:.3f}, precision {c['precision_gagal']:.3f},
  ROC-AUC {c['roc_auc']:.3f} pada {b['ringkas_uji']['n_uji']} film uji.
- **Regresi** (20 fitur, skala log): R² {g['r2']:.3f}, RMSE {g['rmse']:.3f}.
- **Rentang revenue** diambil dari sebaran galat model pada data uji, jadi lebar karena sinyal pra-rilis memang lemah.
- Label "sukses" berarti revenue melebihi budget. Pendapatan streaming dan biaya promosi tidak tercatat, sehingga film
  streaming-first bisa berlabel gagal.
- Pada uji ke film 2023–2024, hasil regresi menurun, jadi anggap angka ini indikasi, bukan angka pasti.
""")

with st.expander("Fitur yang dihitung dari isian Anda"):
    st.write("Klasifikasi")
    st.dataframe(h["fitur"]["cls"].T.rename(columns={0: "nilai"}))
    st.write("Regresi")
    st.dataframe(h["fitur"]["reg"].T.rename(columns={0: "nilai"}))
