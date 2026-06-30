# Traffic Accident Severity — Case 06

Solusi data science untuk **Dinas Perhubungan**: memprediksi tingkat keparahan kecelakaan
(**Ringan / Sedang / Berat**) sebagai sistem peringatan dini alokasi ambulans & petugas.

## Isi Deliverable

| File | Keterangan |
|------|-----------|
| `app.py` | Aplikasi **Streamlit** untuk prediksi real-time |
| `cleaned_accident.csv` | Dataset hasil pembersihan |
| `requirements.txt` | Dependensi Python |


## Ringkasan Hasil

- **Dirty data** (~3% missing + typo/simbol `@` + inkonsistensi huruf) dibersihkan via normalisasi teks
  (`@→a`, Title Case) + imputasi median/modus.
- **EDA** memvalidasi hipotesis: Alkohol (→43% Berat), Hujan Lebat/Berkabut (→44%),
  jam rawan <05/>22 (→37%), Truk (→37%) — semua **signifikan** (Chi-Square p<0.05).
- **Algoritma**: Decision Tree, Random Forest, Multi-class SVM (+ LogReg, KNN, Naive Bayes, Gradient Boosting).
- **A/B Testing** (Repeated Stratified 5-Fold ×3 + paired t-test) → champion **Gradient Boosting**
  (mean Macro F1 ≈ 0.848) mengungguli Random Forest secara **signifikan** (p = 0.0002).
- **Model final**: Macro F1 ≈ **0.856**, Accuracy ≈ **0.87** pada test set.
# traffic-incident-steamlit
# traffic-incident-steamlit
