# 🚦 Traffic Accident Severity — Case 06

Solusi data science untuk **Dinas Perhubungan**: memprediksi tingkat keparahan kecelakaan
(**Ringan / Sedang / Berat**) sebagai sistem peringatan dini alokasi ambulans & petugas.

## 📦 Isi Deliverable

| File | Keterangan |
|------|-----------|
| `Solusi_Accident_Severity.ipynb` | **Notebook utama** — gabungan 4 tahap (Cleaning → Statistik → ML → Feature Importance) + **A/B Testing** untuk memilih best performer |
| `Presentasi_Accident_Severity.pptx` | Dokumen presentasi (7 slide) |
| `app.py` | Aplikasi **Streamlit** untuk prediksi real-time |
| `model_accident_severity.joblib` | Artefak model final (champion + pipeline + metadata) |
| `cleaned_accident.csv` | Dataset hasil pembersihan |
| `requirements.txt` | Dependensi Python |

## 🚀 Cara Menjalankan

```bash
pip install -r requirements.txt

# 1) Jalankan / regenerasi notebook (menghasilkan model & data bersih)
jupyter notebook Solusi_Accident_Severity.ipynb

# 2) Jalankan aplikasi Streamlit
streamlit run app.py
```

## 🔑 Ringkasan Hasil

- **Dirty data** (~3% missing + typo/simbol `@` + inkonsistensi huruf) dibersihkan via normalisasi teks
  (`@→a`, Title Case) + imputasi median/modus.
- **EDA** memvalidasi hipotesis: Alkohol (→43% Berat), Hujan Lebat/Berkabut (→44%),
  jam rawan <05/>22 (→37%), Truk (→37%) — semua **signifikan** (Chi-Square p<0.05).
- **Algoritma**: Decision Tree, Random Forest, Multi-class SVM (+ LogReg, KNN, Naive Bayes, Gradient Boosting).
- **A/B Testing** (Repeated Stratified 5-Fold ×3 + paired t-test) → champion **Gradient Boosting**
  (mean Macro F1 ≈ 0.848) mengungguli Random Forest secara **signifikan** (p = 0.0002).
- **Model final**: Macro F1 ≈ **0.856**, Accuracy ≈ **0.87** pada test set.
# streamlit-traffic
# streamlit-traffic-accident-severity
# streamlit-traffic-accident-severity
# streamlit-traffic-accident-severity
