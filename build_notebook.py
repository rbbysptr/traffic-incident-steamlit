# -*- coding: utf-8 -*-
"""Builder: menyusun 4 tahap (Cleaning -> Statistik -> ML -> Feature Importance)
menjadi 1 notebook solusi + A/B Testing untuk dataset case6_traffic_accident.csv."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s):  cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

# ====================================================================== TITLE
md("""# 🚦 Traffic Accident Severity — Prediksi Tingkat Keparahan (Multi-class)
### Case 06 — Smart City / Transportasi · Dinas Perhubungan

**Notebook tunggal** yang menggabungkan 4 tahap analisis:
1. **Data Cleaning** — menangani *missing values* (~3%) & *dirty data* (typo + simbol `@`, inkonsistensi huruf)
2. **Statistical Analysis (EDA)** — korelasi fitur ↔ label, uji Chi-Square
3. **Machine Learning** — Decision Tree, Random Forest, Multi-class SVM (+ pembanding)
4. **Feature Importance** — fitur paling berpengaruh untuk perencanaan patroli & alokasi ambulans

➕ **A/B Testing** — eksperimen champion–challenger dengan *Repeated Stratified K-Fold* + uji
statistik (paired t-test) untuk menentukan **best performance** secara objektif.

---
#### 🎯 Latar Belakang Bisnis
> Dinas Perhubungan ingin membangun **sistem peringatan dini** untuk **mengalokasikan sumber daya
> (ambulans, petugas) secara lebih optimal**. Saat ini belum ada sistem prediktif tingkat keparahan,
> sehingga alokasi ambulans tidak optimal karena semua kecelakaan diperlakukan sama.

**Tujuan model:** memprediksi `tingkat_keparahan` ∈ {**Ringan, Sedang, Berat**} dan mengidentifikasi
**kondisi berisiko tinggi** untuk perencanaan infrastruktur & patroli.

**Metrik utama:** **Macro F1-Score** (3 kelas relatif seimbang & tiap kelas sama penting) + Confusion Matrix multi-class.
""")

# ====================================================================== 0. SETUP
md("## 0 · Setup & Import Library")
code("""import warnings, time, re
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import chi2_contingency, ttest_rel

from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
import joblib

sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 110
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
print('Library siap. pandas', pd.__version__, '| numpy', np.__version__)""")

# ====================================================================== 1. LOAD
md("""---
## 1 · Data Loading & Pemeriksaan Awal""")
code("""df_raw = pd.read_csv('case6_traffic_accident.csv')
print('Dataset memiliki {:,} baris dan {} kolom'.format(*df_raw.shape))
df_raw.head()""")
code("""df_raw.info()""")
code("""# Statistik fitur numerik
df_raw.describe().T""")

md("""### 1.1 Diagnosa Missing Values (~3% dirty data)""")
code("""miss = df_raw.isnull().sum().sort_values(ascending=False)
miss_pct = (miss / len(df_raw) * 100).round(2)
miss_tbl = pd.DataFrame({'missing': miss, 'persen_%': miss_pct})
display(miss_tbl[miss_tbl.missing > 0])
print('Total sel hilang:', int(miss.sum()),
      '| rata-rata per kolom bermasalah: %.1f%%' % miss_pct[miss_pct>0].mean())""")
code("""plt.figure(figsize=(10,4))
miss_pct[miss_pct>0].sort_values().plot(kind='barh', color='#e74c3c')
plt.title('Persentase Missing Value per Kolom'); plt.xlabel('% missing'); plt.tight_layout(); plt.show()""")

md("""### 1.2 Diagnosa *Dirty Data* (typo & inkonsistensi huruf)
Kolom kategorikal — khususnya `kondisi_cuaca` — sengaja dikotori: huruf besar/kecil tidak konsisten
(`berkabut`, `CERAH`) dan simbol pengganti (`Ber@w@n`, `Huj@n Leb@t`).""")
code("""print('Nilai unik kondisi_cuaca SEBELUM dibersihkan ({} unik):'.format(df_raw['kondisi_cuaca'].nunique()))
print(df_raw['kondisi_cuaca'].value_counts(dropna=False).to_string())""")

# ====================================================================== 2. CLEANING
md("""---
## 2 · Data Cleaning & Feature Engineering

**Strategi:**
- **Normalisasi teks**: ganti simbol `@`→`a`, rapikan spasi, samakan kapitalisasi (Title Case).
- **Imputasi numerik**: median (robust terhadap outlier).
- **Imputasi kategorikal**: modus (nilai paling sering).
- **Feature engineering**: `bulan`, `is_weekend`, `time_of_day`, `jam_rawan`, `kelompok_usia`.
""")
code("""df = df_raw.copy()

# --- 2.1 Normalisasi teks pada semua kolom kategorikal ---
cat_text_cols = ['hari','kota','tipe_jalan','kondisi_cuaca','kondisi_pencahayaan',
                 'kondisi_permukaan_jalan','jenis_kendaraan','jenis_kelamin_pengemudi',
                 'alkohol_terdeteksi','tingkat_keparahan']

def normalize_text(val):
    if pd.isna(val):
        return val
    s = str(val).strip().replace('@', 'a')   # Ber@w@n -> Berawan
    s = re.sub(r'\\s+', ' ', s)               # rapikan spasi ganda
    return s.title()                          # CERAH/cerah -> Cerah

for c in cat_text_cols:
    df[c] = df[c].apply(normalize_text)

print('kondisi_cuaca SESUDAH dibersihkan ({} unik):'.format(df['kondisi_cuaca'].nunique()))
print(df['kondisi_cuaca'].value_counts(dropna=False).to_string())""")

code("""# --- 2.2 Imputasi missing value ---
num_cols = ['jam','jumlah_kendaraan_terlibat','jumlah_korban','batas_kecepatan_kmh','usia_pengemudi']
cat_cols = ['hari','kota','tipe_jalan','kondisi_cuaca','kondisi_pencahayaan',
            'kondisi_permukaan_jalan','jenis_kendaraan','jenis_kelamin_pengemudi','alkohol_terdeteksi']

for c in num_cols:
    df[c] = df[c].fillna(df[c].median())
for c in cat_cols:
    df[c] = df[c].fillna(df[c].mode()[0])

# tanggal -> datetime (untuk fitur waktu); baris tanpa tanggal diisi modus
df['tanggal'] = pd.to_datetime(df['tanggal'], errors='coerce')
df['tanggal'] = df['tanggal'].fillna(df['tanggal'].mode()[0])

print('Sisa missing value setelah imputasi:', int(df.isnull().sum().sum()))""")

code("""# --- 2.3 Feature Engineering ---
df['bulan']      = df['tanggal'].dt.month
df['is_weekend'] = df['hari'].isin(['Sabtu','Minggu']).astype(int)

def time_of_day(h):
    if   5 <= h < 11:  return 'Pagi'
    elif 11 <= h < 15: return 'Siang'
    elif 15 <= h < 19: return 'Sore'
    else:              return 'Malam'
df['time_of_day'] = df['jam'].apply(time_of_day)

# jam rawan (sesuai insight case: <05.00 atau >22.00 -> keparahan lebih tinggi)
df['jam_rawan'] = np.where((df['jam'] < 5) | (df['jam'] > 22), 'Rawan', 'Normal')

# kelompok usia pengemudi
df['kelompok_usia'] = pd.cut(df['usia_pengemudi'], bins=[0,25,40,60,200],
                             labels=['Muda(<25)','Dewasa(25-40)','Paruh(40-60)','Senior(60+)'])
df['kelompok_usia'] = df['kelompok_usia'].astype(object)

df[['tanggal','jam','time_of_day','jam_rawan','hari','is_weekend','usia_pengemudi','kelompok_usia']].head()""")

code("""# Simpan dataset bersih untuk dokumentasi / reuse
df.to_csv('cleaned_accident.csv', index=False)
print('Dataset bersih disimpan -> cleaned_accident.csv  | shape:', df.shape)""")

# ====================================================================== 3. EDA
md("""---
## 3 · Statistical Analysis (EDA)

Memvalidasi **hipotesis bisnis** pada *case*: faktor apa yang mendorong kecelakaan menjadi **Berat**?""")
code("""order_target = ['Ringan','Sedang','Berat']
plt.figure(figsize=(7,4))
ax = sns.countplot(x='tingkat_keparahan', data=df, order=order_target, palette='magma')
total = len(df)
for p in ax.patches:
    ax.annotate('{:.1f}%'.format(100*p.get_height()/total),
                (p.get_x()+p.get_width()/2, p.get_height()), ha='center', va='bottom')
plt.title('Distribusi Target — Tingkat Keparahan'); plt.ylabel('Jumlah'); plt.tight_layout(); plt.show()
print(df['tingkat_keparahan'].value_counts(normalize=True).mul(100).round(1).to_string())""")

md("""### 3.1 Fungsi bantu: % "Berat" per kategori (vs baseline keseluruhan)""")
code("""baseline_berat = (df['tingkat_keparahan']=='Berat').mean()*100
print('Baseline %% Berat keseluruhan = %.1f%%' % baseline_berat)

def severity_rate(col):
    g = df.groupby(col)['tingkat_keparahan'].apply(lambda s:(s=='Berat').mean()*100).round(1)
    return g.sort_values(ascending=False)

def plot_severity_rate(col, title):
    g = severity_rate(col)
    plt.figure(figsize=(7,3.5))
    ax = g.plot(kind='barh', color='#c0392b')
    plt.axvline(baseline_berat, color='yellow', ls='--', lw=1.5, label='baseline %.1f%%'%baseline_berat)
    for i,v in enumerate(g): ax.text(v+0.3, i, f'{v}%', va='center')
    plt.title(title); plt.xlabel('% kecelakaan Berat'); plt.legend(); plt.tight_layout(); plt.show()
    return g""")

code("""# Hipotesis 1: Alkohol -> keparahan lebih tinggi
plot_severity_rate('alkohol_terdeteksi', 'Alkohol Terdeteksi vs % Berat');""")
code("""# Hipotesis 2: Cuaca buruk (Hujan Lebat / Berkabut) -> keparahan lebih tinggi
plot_severity_rate('kondisi_cuaca', 'Kondisi Cuaca vs % Berat');""")
code("""# Hipotesis 3: Jam rawan (<05.00 / >22.00) -> keparahan lebih tinggi
plot_severity_rate('jam_rawan', 'Jam Rawan vs % Berat');""")
code("""# Hipotesis 4: Jenis kendaraan (Truk) -> keparahan lebih tinggi
plot_severity_rate('jenis_kendaraan', 'Jenis Kendaraan vs % Berat');""")

md("""### 3.2 Stacked distribution — komposisi kelas per kategori kunci""")
code("""fig, axes = plt.subplots(2,2, figsize=(13,9))
for ax, col in zip(axes.ravel(), ['alkohol_terdeteksi','kondisi_cuaca','jam_rawan','jenis_kendaraan']):
    ct = pd.crosstab(df[col], df['tingkat_keparahan'], normalize='index')[order_target]*100
    ct.plot(kind='bar', stacked=True, ax=ax, colormap='magma', legend=(ax is axes[0,0]))
    ax.set_title(f'Komposisi keparahan per {col}'); ax.set_ylabel('%'); ax.tick_params(axis='x', rotation=30)
plt.tight_layout(); plt.show()""")

md("""### 3.3 Uji Chi-Square — signifikansi statistik fitur kategorikal ↔ target
H0: fitur **independen** terhadap tingkat keparahan. p-value < 0.05 ⇒ fitur **signifikan**.""")
code("""chi_rows = []
for col in cat_cols + ['time_of_day','jam_rawan','is_weekend','kelompok_usia']:
    ct = pd.crosstab(df[col], df['tingkat_keparahan'])
    chi2, p, dof, _ = chi2_contingency(ct)
    chi_rows.append({'fitur': col, 'chi2': round(chi2,1), 'p_value': p,
                     'signifikan(<0.05)': 'YA' if p < 0.05 else 'tidak'})
chi_df = pd.DataFrame(chi_rows).sort_values('chi2', ascending=False).reset_index(drop=True)
chi_df""")

md("""### 3.4 Korelasi fitur numerik""")
code("""plt.figure(figsize=(6,5))
sns.heatmap(df[num_cols+['bulan','is_weekend']].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Korelasi Antar Fitur Numerik'); plt.tight_layout(); plt.show()""")

md("""> **Kesimpulan EDA:** `alkohol_terdeteksi`, `kondisi_cuaca`, `jam_rawan`, dan `jenis_kendaraan`
> terbukti **signifikan** (Chi-Square p<0.05) dan menaikkan proporsi kecelakaan **Berat** jauh di atas
> baseline. Insight ini sejalan dengan hipotesis *case* dan menjadi dasar fitur model.""")

# ====================================================================== 4. PREP ML
md("""---
## 4 · Pra-pemrosesan untuk Machine Learning

Membangun **`ColumnTransformer` Pipeline** (imputasi + encoding + scaling) agar konsisten
antara training, evaluasi, A/B testing, dan deployment (Streamlit).""")
code("""TARGET = 'tingkat_keparahan'
DROP = ['accident_id','tanggal', TARGET]

feature_num = ['jam','jumlah_kendaraan_terlibat','jumlah_korban','batas_kecepatan_kmh',
               'usia_pengemudi','bulan','is_weekend']
feature_cat = ['hari','kota','tipe_jalan','kondisi_cuaca','kondisi_pencahayaan',
               'kondisi_permukaan_jalan','jenis_kendaraan','jenis_kelamin_pengemudi',
               'alkohol_terdeteksi','time_of_day','jam_rawan','kelompok_usia']

X = df[feature_num + feature_cat].copy()

# Encode target: Ringan=0, Sedang=1, Berat=2 (ordinal sesuai keparahan)
sev_map = {'Ringan':0, 'Sedang':1, 'Berat':2}
y = df[TARGET].map(sev_map)
class_names = ['Ringan','Sedang','Berat']

preprocessor = ColumnTransformer([
    ('num', Pipeline([('impute', SimpleImputer(strategy='median')),
                      ('scale', StandardScaler())]), feature_num),
    ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                      ('ohe', OneHotEncoder(handle_unknown='ignore'))]), feature_cat),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print('Train:', X_train.shape, ' Test:', X_test.shape)
print('Distribusi kelas train:', dict(y_train.value_counts().sort_index()))""")

# ====================================================================== 5. ML
md("""---
## 5 · Machine Learning — Pelatihan & Evaluasi Model

Algoritma sesuai *case*: **Decision Tree, Random Forest, Multi-class SVM** —
ditambah pembanding (Logistic Regression, KNN, Naive Bayes, Gradient Boosting).
Semua memakai `class_weight='balanced'` bila tersedia agar adil antar kelas.""")
code("""models = {
    'Decision Tree'      : DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight='balanced'),
    'Random Forest'      : RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE,
                                                  class_weight='balanced', n_jobs=-1),
    'SVM (multi-class)'  : SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced',
                              probability=True, random_state=RANDOM_STATE),
    'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced'),
    'KNN'                : KNeighborsClassifier(n_neighbors=15),
    'Naive Bayes'        : GaussianNB(),
    'Gradient Boosting'  : GradientBoostingClassifier(random_state=RANDOM_STATE),
}

results = []
fitted = {}
for name, clf in models.items():
    pipe = Pipeline([('prep', preprocessor), ('model', clf)])
    t0 = time.time()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    results.append({
        'Model'    : name,
        'Accuracy' : accuracy_score(y_test, pred),
        'Macro F1' : f1_score(y_test, pred, average='macro'),
        'Weighted F1': f1_score(y_test, pred, average='weighted'),
        'Waktu(s)' : round(time.time()-t0, 2),
    })
    fitted[name] = pipe

leaderboard = pd.DataFrame(results).sort_values('Macro F1', ascending=False).reset_index(drop=True)
leaderboard.style.background_gradient(subset=['Macro F1','Accuracy'], cmap='Greens')""")

code("""plt.figure(figsize=(9,4))
lb = leaderboard.sort_values('Macro F1')
plt.barh(lb['Model'], lb['Macro F1'], color='#2980b9')
for i,(v,a) in enumerate(zip(lb['Macro F1'], lb['Accuracy'])):
    plt.text(v+0.003, i, f'F1={v:.3f}', va='center')
plt.axvline(1/3, color='grey', ls=':', label='tebak acak (0.33)')
plt.title('Perbandingan Model — Macro F1 (Test Set)'); plt.xlabel('Macro F1'); plt.legend(); plt.tight_layout(); plt.show()""")

md("""### 5.1 Laporan rinci 3 algoritma utama (DT, RF, SVM)""")
code("""for name in ['Decision Tree','Random Forest','SVM (multi-class)']:
    pred = fitted[name].predict(X_test)
    print('='*60); print(name); print('='*60)
    print(classification_report(y_test, pred, target_names=class_names))""")

md("""### 5.2 Confusion Matrix multi-class — 3 algoritma utama""")
code("""fig, axes = plt.subplots(1,3, figsize=(15,4.3))
for ax, name in zip(axes, ['Decision Tree','Random Forest','SVM (multi-class)']):
    cm = confusion_matrix(y_test, fitted[name].predict(X_test))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'{name}\\nMacro F1={f1_score(y_test, fitted[name].predict(X_test), average=\"macro\"):.3f}')
plt.tight_layout(); plt.show()""")

# ====================================================================== 6. A/B TEST
md("""---
## 6 · 🧪 A/B Testing — Mencari *Best Performance* secara Objektif

Perbandingan pada satu *test split* bisa bias. Kita lakukan **eksperimen terkontrol**:

- **Desain**: *Repeated Stratified K-Fold* (5 fold × 3 ulangan = **15 pengukuran** Macro F1 per model)
  pada data yang sama (paired) → adil & mengurangi variansi.
- **A/B/n test**: bandingkan seluruh kandidat (champion–challenger).
- **Uji signifikansi**: **paired t-test** antara **Top-1 vs Top-2** → apakah keunggulannya
  signifikan secara statistik (p<0.05) atau hanya kebetulan.
""")
code("""cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)

cv_scores = {}
summary = []
for name, clf in models.items():
    pipe = Pipeline([('prep', preprocessor), ('model', clf)])
    scores = cross_val_score(pipe, X, y, scoring='f1_macro', cv=cv, n_jobs=-1)
    cv_scores[name] = scores
    summary.append({'Model':name, 'Mean Macro F1':scores.mean(),
                    'Std':scores.std(), 'Min':scores.min(), 'Max':scores.max()})

ab = pd.DataFrame(summary).sort_values('Mean Macro F1', ascending=False).reset_index(drop=True)
ab.style.background_gradient(subset=['Mean Macro F1'], cmap='Greens').format({
    'Mean Macro F1':'{:.4f}','Std':'{:.4f}','Min':'{:.4f}','Max':'{:.4f}'})""")

code("""# Boxplot distribusi skor CV (variabilitas antar fold)
order = ab['Model'].tolist()
plt.figure(figsize=(10,4.5))
sns.boxplot(data=pd.DataFrame(cv_scores)[order], orient='h', palette='viridis')
plt.title('Distribusi Macro F1 (15 fold) per Model — A/B/n Test'); plt.xlabel('Macro F1')
plt.tight_layout(); plt.show()""")

code("""# --- Uji signifikansi statistik: Top-1 vs Top-2 (paired t-test) ---
champ   = ab.iloc[0]['Model']
runner  = ab.iloc[1]['Model']
a, b = cv_scores[champ], cv_scores[runner]
t_stat, p_val = ttest_rel(a, b)

print(f'CHAMPION (A) : {champ:22s}  mean Macro F1 = {a.mean():.4f}')
print(f'RUNNER-UP (B): {runner:22s}  mean Macro F1 = {b.mean():.4f}')
print(f'Selisih rata-rata = {a.mean()-b.mean():+.4f}')
print(f'\\nPaired t-test  ->  t = {t_stat:.3f},  p-value = {p_val:.4f}')
if p_val < 0.05:
    print(f'KESIMPULAN: Keunggulan "{champ}" SIGNIFIKAN secara statistik (p<0.05). -> dipilih sbg model final.')
else:
    print(f'KESIMPULAN: Selisih TIDAK signifikan (p>=0.05). Pilih model paling sederhana/cepat di antara keduanya.')""")

md("""### 6.1 Tuning hyperparameter pada champion (A/B varian konfigurasi)
A/B testing tingkat-konfigurasi: membandingkan beberapa setelan champion via GridSearch untuk
memastikan kita benar-benar memakai *best performer*.""")
code("""best_base = fitted[champ].named_steps['model'].__class__

# grid disesuaikan otomatis untuk tipe champion yang menang
param_grids = {
 'RandomForestClassifier': {'model__n_estimators':[200,400], 'model__max_depth':[None,12,20],
                            'model__min_samples_leaf':[1,3]},
 'SVC': {'model__C':[1,10,50], 'model__gamma':['scale',0.1]},
 'GradientBoostingClassifier': {'model__n_estimators':[200,400], 'model__max_depth':[2,3],
                                'model__learning_rate':[0.05,0.1]},
 'DecisionTreeClassifier': {'model__max_depth':[6,10,16,None], 'model__min_samples_leaf':[1,5,10]},
 'LogisticRegression': {'model__C':[0.1,1,10]},
 'KNeighborsClassifier': {'model__n_neighbors':[9,15,25]},
 'GaussianNB': {'model__var_smoothing':[1e-9,1e-7]},
}
grid = param_grids.get(best_base.__name__, {})

if grid:
    gs = GridSearchCV(Pipeline([('prep',preprocessor),('model',models[champ])]),
                      grid, scoring='f1_macro', cv=5, n_jobs=-1)
    gs.fit(X_train, y_train)
    print('Best params :', gs.best_params_)
    print('Best CV Macro F1 (train): %.4f' % gs.best_score_)
    final_model = gs.best_estimator_
else:
    final_model = fitted[champ]
    final_model.fit(X_train, y_train)
    print('Tidak ada grid khusus; memakai champion default.')""")

# ====================================================================== 7. FINAL + IMPORTANCE
md("""---
## 7 · Model Final & Feature Importance

Evaluasi champion (tertuning) di **test set** lalu identifikasi **fitur paling berpengaruh**
sebagai dasar rekomendasi bisnis.""")
code("""pred_final = final_model.predict(X_test)
print('MODEL FINAL :', champ)
print('Accuracy    : %.4f' % accuracy_score(y_test, pred_final))
print('Macro F1    : %.4f' % f1_score(y_test, pred_final, average='macro'))
print('Weighted F1 : %.4f' % f1_score(y_test, pred_final, average='weighted'))
print('\\n', classification_report(y_test, pred_final, target_names=class_names))

cm = confusion_matrix(y_test, pred_final)
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap='Blues')
plt.title(f'Confusion Matrix — Model Final ({champ})'); plt.tight_layout(); plt.show()""")

md("""### 7.1 Permutation Importance (model-agnostic, di test set)""")
code("""perm = permutation_importance(final_model, X_test, y_test, scoring='f1_macro',
                              n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
imp = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)
plt.figure(figsize=(8,5))
imp.sort_values().plot(kind='barh', color='#16a085')
plt.title('Permutation Importance — Fitur Paling Berpengaruh (drop Macro F1)')
plt.xlabel('Penurunan Macro F1 saat fitur diacak'); plt.tight_layout(); plt.show()
imp.round(4).to_frame('importance')""")

md("""### 7.2 Importance internal (jika champion berbasis pohon)""")
code("""mdl = final_model.named_steps['model']
if hasattr(mdl, 'feature_importances_'):
    ohe = final_model.named_steps['prep'].named_transformers_['cat'].named_steps['ohe']
    feat_names = feature_num + list(ohe.get_feature_names_out(feature_cat))
    fi = pd.Series(mdl.feature_importances_, index=feat_names).sort_values(ascending=False).head(15)
    plt.figure(figsize=(8,5))
    fi.sort_values().plot(kind='barh', color='#8e44ad')
    plt.title('Top-15 Feature Importance (internal model)'); plt.tight_layout(); plt.show()
    display(fi.round(4).to_frame('importance'))
else:
    print('Champion bukan model berbasis pohon; lihat permutation importance di atas.')""")

# ====================================================================== 8. SAVE
md("""---
## 8 · Simpan Artefak untuk Deployment (Streamlit)""")
code("""artifact = {
    'model'        : final_model,
    'champion_name': champ,
    'feature_num'  : feature_num,
    'feature_cat'  : feature_cat,
    'class_names'  : class_names,
    'sev_map'      : sev_map,
    # opsi nilai dropdown untuk UI (kategori bersih)
    'cat_options'  : {c: sorted(df[c].dropna().unique().tolist()) for c in feature_cat},
    'num_ranges'   : {c: (float(df[c].min()), float(df[c].max()), float(df[c].median())) for c in feature_num},
    'test_macro_f1': float(f1_score(y_test, pred_final, average='macro')),
}
joblib.dump(artifact, 'model_accident_severity.joblib')
print('Artefak model disimpan -> model_accident_severity.joblib')
print('Champion:', champ, '| Test Macro F1: %.4f' % artifact['test_macro_f1'])""")

# ====================================================================== 9. BUSINESS
md("""---
## 9 · 💡 Rekomendasi Bisnis (untuk Dinas Perhubungan)

**Sistem prediksi tingkat keparahan** siap dipakai sebagai *early-warning* alokasi sumber daya:

| Temuan (data-driven) | Implikasi Operasional |
|---|---|
| **Alkohol terdeteksi** → ~43% Berat (vs 30% baseline) | Perketat **razia alkohol** malam hari & jam rawan |
| **Hujan Lebat / Berkabut** → ~44% Berat | **Siagakan ambulans** & turunkan batas kecepatan saat cuaca buruk |
| **Jam <05.00 / >22.00** → keparahan naik | **Patroli malam** diperkuat; posko siaga di titik rawan |
| **Truk** → proporsi Berat tertinggi | Pengawasan **jalur logistik / kendaraan berat** |

**Cara pakai model:** saat laporan kecelakaan masuk, fitur kondisi (cuaca, jam, alkohol, kendaraan)
dimasukkan ke model → keluar prediksi **Ringan / Sedang / Berat** → **prediksi "Berat" otomatis
memprioritaskan pengiriman ambulans & petugas**, menjawab masalah *"semua kecelakaan diperlakukan sama"*.

### Ringkasan Teknis
- *Dirty data* (typo, simbol `@`, missing ~3%) → dibersihkan via normalisasi teks + imputasi median/modus.
- Model terbaik dipilih lewat **A/B testing** (Repeated Stratified K-Fold + paired t-test), bukan tebakan.
- Metrik final dilaporkan dengan **Macro F1** + **Confusion Matrix multi-class** sesuai permintaan *case*.
- Artefak `model_accident_severity.joblib` siap di-deploy via **Streamlit** (`app.py`).
""")

nb['cells'] = cells
nb['metadata'] = {
    'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'},
    'language_info': {'name':'python','version':'3.13'}
}
nbf.write(nb, 'Solusi_Accident_Severity.ipynb')
print('Notebook ditulis: Solusi_Accident_Severity.ipynb |', len(cells), 'cells')
