# -*- coding: utf-8 -*-
"""
Traffic Accident Severity - Streamlit App
Sistem peringatan dini prediksi tingkat keparahan kecelakaan untuk Dinas Perhubungan.

Jalankan:  streamlit run app.py
Prasyarat: file 'model_accident_severity.joblib' dan 'cleaned_accident.csv'
           (dihasilkan oleh Solusi_Accident_Severity.ipynb)
"""
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
import joblib

st.set_page_config(page_title="Prediksi Keparahan Kecelakaan", layout="wide")

# ----------------------------------------------------------------- LOAD
@st.cache_resource
def load_artifact(path="model_accident_severity.joblib"):
    return joblib.load(path)

@st.cache_data
def load_data(path="cleaned_accident.csv"):
    return pd.read_csv(path)

try:
    art = load_artifact()
except FileNotFoundError:
    st.error("File 'model_accident_severity.joblib' tidak ditemukan. "
             "Jalankan notebook 'Solusi_Accident_Severity.ipynb' terlebih dahulu.")
    st.stop()

try:
    df = load_data()
except FileNotFoundError:
    df = None

model       = art["model"]
champ       = art["champion_name"]
feature_num = art["feature_num"]
feature_cat = art["feature_cat"]
class_names = art["class_names"]
cat_options = art["cat_options"]
num_ranges  = art["num_ranges"]
test_f1     = art.get("test_macro_f1", None)

SEV_COLOR = {"Ringan": "#27ae60", "Sedang": "#f39c12", "Berat": "#c0392b"}
SEV_ACTION = {
    "Ringan": "Penanganan standar. Cukup petugas lalu lintas; ambulans tidak prioritas.",
    "Sedang": "Siagakan 1 unit ambulans + petugas. Pantau perkembangan korban.",
    "Berat":  "PRIORITAS TINGGI. Kirim ambulans + tim medis segera. Koordinasi RS terdekat.",
}

# ----------------------------------------------------------------- HEADER
st.markdown(
    f"""
    <div style="background:linear-gradient(90deg,#f5f5f5,#e8e8e8);padding:18px 24px;border-radius:10px">
      <h1 style="color:#111111;margin:0">Prediksi Tingkat Keparahan Kecelakaan</h1>
      <p style="color:#333333;margin:4px 0 0 0">
      Dinas Perhubungan: sistem peringatan dini alokasi ambulans dan petugas</p>
    </div>
    """, unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
c1.metric("Model Champion", champ)
c2.metric("Macro F1 (test)", f"{test_f1:.3f}" if test_f1 else "-")
c3.metric("Kelas Output", " / ".join(class_names))

tab_pred, tab_eksplor = st.tabs(["Prediksi", "Eksplorasi Data (Filter Dinamis)"])

#TAB 1 PREDIKSI
with tab_pred:
    st.sidebar.header("Input Kondisi Kecelakaan")

    LABELS = {
        "jam": "Jam kejadian (0-23)",
        "jumlah_kendaraan_terlibat": "Jumlah kendaraan terlibat",
        "jumlah_korban": "Jumlah korban",
        "batas_kecepatan_kmh": "Batas kecepatan (km/h)",
        "usia_pengemudi": "Usia pengemudi",
        "bulan": "Bulan (1-12)",
        "is_weekend": "Akhir pekan (1=ya, 0=tidak)",
    }

    def num_input(col):
        lo, hi, med = (float(v) for v in num_ranges[col])
        step = 1.0 if (hi - lo) > 5 else 0.5
        return st.sidebar.slider(LABELS.get(col, col), lo, hi, med, step=step)

    user = {}
    st.sidebar.subheader("Fitur Numerik")
    for col in feature_num:
        user[col] = num_input(col)

    st.sidebar.subheader("Fitur Kategorikal")
    for col in feature_cat:
        user[col] = st.sidebar.selectbox(col.replace("_", " ").title(), cat_options[col])

    def predict(row):
        X = pd.DataFrame([row])[feature_num + feature_cat]
        pred = int(model.predict(X)[0])
        proba = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
        return class_names[pred], proba

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Ringkasan Input")
        show = {**{k: user[k] for k in feature_cat}, **{k: user[k] for k in feature_num}}
        st.dataframe(pd.DataFrame(show.items(), columns=["Fitur", "Nilai"]),
                     hide_index=True, use_container_width=True)

    with right:
        st.subheader("Hasil Prediksi")
        if st.button("Prediksi Tingkat Keparahan", type="primary", use_container_width=True):
            label, proba = predict(user)
            color = SEV_COLOR[label]
            st.markdown(
                f"""<div style="background:{color};padding:22px;border-radius:10px;text-align:center">
                      <h2 style="color:white;margin:0">{label.upper()}</h2>
                    </div>""", unsafe_allow_html=True)
            st.info(f"Rekomendasi aksi: {SEV_ACTION[label]}")
            if proba is not None:
                pr = pd.DataFrame({"Kelas": class_names, "Probabilitas": proba})
                chart = alt.Chart(pr).mark_bar(color="#f39c12").encode(
                    x=alt.X("Kelas:N", sort=None),
                    y=alt.Y("Probabilitas:Q"),
                    tooltip=["Kelas", "Probabilitas"]
                )
                st.altair_chart(chart, use_container_width=True)
                st.caption("Distribusi probabilitas tiap kelas.")
        else:
            st.write("Klik tombol untuk menjalankan prediksi.")

#TAB 2 EKSPLORASI / FILTER DINAMIS
with tab_eksplor:
    if df is None:
        st.warning("File 'cleaned_accident.csv' tidak ditemukan. "
                   "Jalankan notebook untuk menghasilkan dataset bersih.")
    else:
        st.subheader("Filter Dinamis Dataset")
        st.caption("Saring data kecelakaan secara interaktif. Semua ringkasan dan grafik "
                   "di bawah akan menyesuaikan otomatis dengan filter yang dipilih.")

        # --- Kontrol filter (dinamis: opsi diambil langsung dari data) ---
        f1, f2, f3 = st.columns(3)
        with f1:
            kota = st.multiselect("Kota", sorted(df["kota"].dropna().unique()))
            cuaca = st.multiselect("Kondisi Cuaca", sorted(df["kondisi_cuaca"].dropna().unique()))
        with f2:
            kendaraan = st.multiselect("Jenis Kendaraan", sorted(df["jenis_kendaraan"].dropna().unique()))
            alkohol = st.multiselect("Alkohol Terdeteksi", sorted(df["alkohol_terdeteksi"].dropna().unique()))
        with f3:
            keparahan = st.multiselect("Tingkat Keparahan", class_names)
            jam_rawan = st.multiselect("Kategori Jam", sorted(df["jam_rawan"].dropna().unique()))

        s1, s2 = st.columns(2)
        with s1:
            umin, umax = int(df["usia_pengemudi"].min()), int(df["usia_pengemudi"].max())
            usia = st.slider("Rentang Usia Pengemudi", umin, umax, (umin, umax))
        with s2:
            jmin, jmax = int(df["jam"].min()), int(df["jam"].max())
            jam = st.slider("Rentang Jam Kejadian", jmin, jmax, (jmin, jmax))

        # --- Terapkan filter ---
        mask = pd.Series(True, index=df.index)
        if kota:      mask &= df["kota"].isin(kota)
        if cuaca:     mask &= df["kondisi_cuaca"].isin(cuaca)
        if kendaraan: mask &= df["jenis_kendaraan"].isin(kendaraan)
        if alkohol:   mask &= df["alkohol_terdeteksi"].isin(alkohol)
        if keparahan: mask &= df["tingkat_keparahan"].isin(keparahan)
        if jam_rawan: mask &= df["jam_rawan"].isin(jam_rawan)
        mask &= df["usia_pengemudi"].between(*usia)
        mask &= df["jam"].between(*jam)
        fdf = df[mask]

        # --- Ringkasan metrik dinamis ---
        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        total = len(fdf)
        pct_berat = (fdf["tingkat_keparahan"] == "Berat").mean() * 100 if total else 0
        m1.metric("Jumlah Kecelakaan", f"{total:,}")
        m2.metric("Persen Berat", f"{pct_berat:.1f}%",
                  delta=f"{pct_berat - (df['tingkat_keparahan']=='Berat').mean()*100:+.1f}% vs total")
        m3.metric("Rata-rata Korban", f"{fdf['jumlah_korban'].mean():.2f}" if total else "-")
        m4.metric("Rata-rata Usia", f"{fdf['usia_pengemudi'].mean():.0f}" if total else "-")

        if total == 0:
            st.warning("Tidak ada data yang cocok dengan filter. Longgarkan kriteria.")
        else:
            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**Distribusi Tingkat Keparahan**")
                dist = fdf["tingkat_keparahan"].value_counts().reindex(class_names).fillna(0)
                dist_df = dist.reset_index()
                dist_df.columns = ["Kelas", "Jumlah"]
                chart = alt.Chart(dist_df).mark_bar(color="#f39c12").encode(
                    x=alt.X("Kelas:N", sort=class_names),
                    y=alt.Y("Jumlah:Q"),
                    tooltip=["Kelas", "Jumlah"]
                )
                st.altair_chart(chart, use_container_width=True)
            with g2:
                dim = st.selectbox("Lihat persen Berat per dimensi",
                                   ["kondisi_cuaca", "jenis_kendaraan", "kota",
                                    "jam_rawan", "alkohol_terdeteksi", "tipe_jalan"])
                rate = (fdf.groupby(dim)["tingkat_keparahan"]
                        .apply(lambda s: (s == "Berat").mean() * 100)
                        .round(1).sort_values(ascending=False))
                rate_df = rate.reset_index()
                rate_df.columns = [dim, "Persentase"]
                st.markdown(f"**Persen Berat per {dim}**")
                chart = alt.Chart(rate_df).mark_bar(color="#f39c12").encode(
                    x=alt.X(f"{dim}:N", sort=alt.EncodingSortField(field="Persentase", order="descending")),
                    y=alt.Y("Persentase:Q"),
                    tooltip=[dim, "Persentase"]
                )
                st.altair_chart(chart, use_container_width=True)

            st.markdown("**Data Terfilter**")
            st.dataframe(fdf, use_container_width=True, height=280)
            st.download_button("Unduh data terfilter (CSV)",
                               fdf.to_csv(index=False).encode("utf-8"),
                               "accident_filtered.csv", "text/csv")

# FOOTER
with st.expander("Tentang model dan faktor risiko utama"):
    st.markdown(
        """
        Faktor risiko paling berpengaruh (analisis data):
        - Alkohol terdeteksi: sekitar 43% berakhir Berat (vs 30% rata-rata)
        - Hujan Lebat / Berkabut: sekitar 44% Berat
        - Jam rawan (kurang dari 05.00 atau lebih dari 22.00): keparahan meningkat
        - Truk: proporsi Berat tertinggi

        Model dilatih pada 3.000 data kecelakaan (Decision Tree, Random Forest, SVM,
        Gradient Boosting, dll). Champion dipilih lewat A/B testing dengan uji statistik,
        dipakai untuk memprioritaskan pengiriman ambulans pada kasus berisiko Berat.
        """)
