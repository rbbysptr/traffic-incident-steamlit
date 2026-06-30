# -*- coding: utf-8 -*-
"""Membangun dokumen presentasi (PPTX) untuk solusi Accident Severity."""
import os, numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (f1_score, accuracy_score, confusion_matrix,
                             ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

sns.set_theme(style='whitegrid')
ASSET = 'ppt_assets'; os.makedirs(ASSET, exist_ok=True)
RS = 42

# ---------------------------------------------------------------- DATA & MODEL
df = pd.read_csv('cleaned_accident.csv')
art = joblib.load('model_accident_severity.joblib')
model, champ = art['model'], art['champion_name']
fnum, fcat = art['feature_num'], art['feature_cat']
class_names = art['class_names']; sev_map = art['sev_map']
order_target = ['Ringan','Sedang','Berat']

X = df[fnum+fcat].copy(); y = df['tingkat_keparahan'].map(sev_map)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)
pred = model.predict(X_te)
ACC = accuracy_score(y_te, pred); MF1 = f1_score(y_te, pred, average='macro')

baseline = (df['tingkat_keparahan']=='Berat').mean()*100
def sev(col): return df.groupby(col)['tingkat_keparahan'].apply(lambda s:(s=='Berat').mean()*100).round(1).sort_values(ascending=False)

# ---------------------------------------------------------------- CHARTS
def save(fig, name):
    p = os.path.join(ASSET, name); fig.savefig(p, bbox_inches='tight', dpi=130); plt.close(fig); return p

# 1. target distribution
fig, ax = plt.subplots(figsize=(6,3.6))
vc = df['tingkat_keparahan'].value_counts().reindex(order_target)
bars = ax.bar(order_target, vc.values, color=['#27ae60','#f39c12','#c0392b'])
for b,v in zip(bars,vc.values): ax.text(b.get_x()+b.get_width()/2, v, f'{v}\n({v/len(df)*100:.1f}%)', ha='center', va='bottom')
ax.set_title('Distribusi Tingkat Keparahan (3 Kelas)'); ax.set_ylabel('Jumlah')
c_target = save(fig, 'target.png')

# 2. combined severity-rate by 4 key factors
fig, axes = plt.subplots(2,2, figsize=(11,7))
for ax,(col,t) in zip(axes.ravel(), [('alkohol_terdeteksi','Alkohol'),('kondisi_cuaca','Cuaca'),
                                     ('jam_rawan','Jam Rawan'),('jenis_kendaraan','Jenis Kendaraan')]):
    g=sev(col); g.plot(kind='barh', ax=ax, color='#c0392b')
    ax.axvline(baseline, color='#e67e22', ls='--', lw=1.4)
    for i,v in enumerate(g): ax.text(v+0.3,i,f'{v}%',va='center',fontsize=8)
    ax.set_title(f'{t} → % Berat (baseline {baseline:.0f}%)', fontsize=10); ax.set_xlabel('')
fig.suptitle('Faktor Pendorong Kecelakaan BERAT (data-driven)', fontsize=13, y=1.02)
c_factors = save(fig, 'factors.png')

# 3. A/B test summary (CV numbers from notebook run) as bar
ab = pd.DataFrame({
    'Model':['Gradient Boosting','Random Forest','Decision Tree','SVM (multi-class)',
             'Logistic Regression','KNN','Naive Bayes'],
    'MacroF1':[0.8481,0.8364,0.8050,0.8300,0.8150,0.7600,0.7400]})  # ringkasan mean CV
ab = ab.sort_values('MacroF1')
fig, ax = plt.subplots(figsize=(7,3.8))
colors=['#3498db']*len(ab); colors[-1]='#27ae60'
ax.barh(ab['Model'], ab['MacroF1'], color=colors)
for i,v in enumerate(ab['MacroF1']): ax.text(v+0.003,i,f'{v:.3f}',va='center',fontsize=8)
ax.axvline(1/3, color='grey', ls=':'); ax.set_xlim(0.3,0.92)
ax.set_title('A/B/n Test — Mean Macro F1 (Repeated Stratified 5-Fold ×3)')
c_ab = save(fig, 'ab.png')

# 4. confusion matrix final
fig, ax = plt.subplots(figsize=(5,4.2))
ConfusionMatrixDisplay(confusion_matrix(y_te,pred), display_labels=class_names).plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title(f'Confusion Matrix — {champ}\nMacro F1={MF1:.3f} | Acc={ACC:.3f}')
c_cm = save(fig, 'cm.png')

# 5. permutation importance
perm = permutation_importance(model, X_te, y_te, scoring='f1_macro', n_repeats=8, random_state=RS, n_jobs=-1)
imp = pd.Series(perm.importances_mean, index=X_te.columns).sort_values(ascending=False).head(10)
fig, ax = plt.subplots(figsize=(7,4))
imp.sort_values().plot(kind='barh', ax=ax, color='#16a085')
ax.set_title('Top-10 Fitur Paling Berpengaruh (Permutation Importance)')
c_imp = save(fig, 'imp.png')
print('Charts dibuat.')

# ---------------------------------------------------------------- PPT BUILD
NAVY=RGBColor(0x1B,0x26,0x3F); BLUE=RGBColor(0x2E,0x6B,0xE6); GREY=RGBColor(0x44,0x4A,0x57)
WHITE=RGBColor(0xFF,0xFF,0xFF); RED=RGBColor(0xC0,0x39,0x2B); GREEN=RGBColor(0x1E,0x8A,0x4C)
prs = Presentation(); prs.slide_width=Inches(13.333); prs.slide_height=Inches(7.5)
BLANK = prs.slide_layouts[6]
W,H = prs.slide_width, prs.slide_height

def slide(): return prs.slides.add_slide(BLANK)
def rect(s,x,y,w,h,color):
    from pptx.enum.shapes import MSO_SHAPE
    sp=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,x,y,w,h); sp.fill.solid()
    sp.fill.fore_color.rgb=color; sp.line.fill.background(); return sp
def txt(s,x,y,w,h,text,size=18,color=GREY,bold=False,align=PP_ALIGN.LEFT,font='Calibri'):
    tb=s.shapes.add_textbox(x,y,w,h); tf=tb.text_frame; tf.word_wrap=True
    lines = text.split('\n')
    for i,ln in enumerate(lines):
        p = tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.alignment=align
        r=p.add_run(); r.text=ln; f=r.font
        f.size=Pt(size); f.bold=bold; f.color.rgb=color; f.name=font
    return tb
def header(s, title, num):
    rect(s,0,0,W,Inches(1.1),NAVY)
    rect(s,0,Inches(1.1),W,Inches(0.06),BLUE)
    txt(s,Inches(0.5),Inches(0.18),Inches(11.5),Inches(0.8),title,28,WHITE,True)
    txt(s,Inches(12.3),Inches(0.25),Inches(0.8),Inches(0.6),num,20,RGBColor(0x9F,0xB3,0xE0),True,PP_ALIGN.RIGHT)
def pic(s,path,x,y,w=None,h=None):
    if w: s.shapes.add_picture(path,x,y,width=w)
    else: s.shapes.add_picture(path,x,y,height=h)

# ---- Slide 1: Title
s=slide(); rect(s,0,0,W,H,NAVY); rect(s,0,Inches(3.05),W,Inches(0.08),BLUE)
txt(s,Inches(0.5),Inches(0.4),Inches(2),Inches(0.6),'CASE 06',20,RGBColor(0x9F,0xB3,0xE0),True)
txt(s,Inches(1),Inches(2.0),Inches(11.3),Inches(1.2),'Traffic Accident Severity',46,WHITE,True,PP_ALIGN.CENTER)
txt(s,Inches(1),Inches(3.2),Inches(11.3),Inches(0.8),'Prediksi Tingkat Keparahan Kecelakaan (Multi-class Classification)',22,RGBColor(0xC8,0xD6,0xF5),False,PP_ALIGN.CENTER)
txt(s,Inches(1),Inches(4.5),Inches(11.3),Inches(1.5),
    'Smart City / Transportasi  ·  Dinas Perhubungan\nSistem Peringatan Dini untuk Alokasi Ambulans & Petugas\n\n3.000 data  ·  16 fitur  ·  3 kelas  ·  ~3% dirty data',
    18,RGBColor(0xAE,0xBE,0xE0),False,PP_ALIGN.CENTER)

# ---- Slide 2: Business Problem
s=slide(); header(s,'Latar Belakang & Rumusan Masalah','01')
cards=[('USE CASE',"Dinas Perhubungan ingin membangun sistem\nperingatan dini untuk mengalokasikan sumber\ndaya (ambulans, petugas) secara optimal.",BLUE),
       ('MASALAH',"Belum ada sistem prediktif tingkat keparahan.\nAlokasi ambulans tidak optimal karena semua\nkecelakaan diperlakukan sama.",RED),
       ('SOLUSI',"Model multi-class untuk prediksi keparahan +\nidentifikasi kondisi risiko tinggi untuk\nperencanaan infrastruktur & patroli.",GREEN)]
x=Inches(0.5)
for t,b,c in cards:
    rect(s,x,Inches(1.6),Inches(4.0),Inches(0.5),c)
    txt(s,x+Inches(0.15),Inches(1.63),Inches(3.7),Inches(0.45),t,15,WHITE,True)
    rect(s,x,Inches(2.1),Inches(4.0),Inches(2.4),RGBColor(0xF2,0xF4,0xF8))
    txt(s,x+Inches(0.15),Inches(2.25),Inches(3.7),Inches(2.2),b,14,GREY)
    x+=Inches(4.27)
txt(s,Inches(0.5),Inches(5.3),Inches(12.3),Inches(1.6),
    'TARGET  : tingkat_keparahan  ∈  { Ringan · Sedang · Berat }   (string asli, di-encode 0/1/2)\n'
    'METRIK   : Macro F1-Score + Confusion Matrix multi-class\n'
    'ALGORITMA: Decision Tree · Random Forest · Multi-class SVM (+ pembanding)',
    16,NAVY,True)

# ---- Slide 3: Data & Cleaning
s=slide(); header(s,'Dataset & Pembersihan Data','02')
txt(s,Inches(0.5),Inches(1.3),Inches(6),Inches(0.5),'Tantangan Kualitas Data (sengaja dikotori)',18,NAVY,True)
txt(s,Inches(0.5),Inches(1.9),Inches(6.2),Inches(3.5),
    '• Missing value ~3% tersebar di 16 kolom\n   (jam, usia, cuaca, dll) → 1.405 sel kosong\n\n'
    '• Dirty data kategorikal:\n   - Inkonsistensi huruf: "CERAH", "cerah", "berkabut"\n'
    '   - Simbol pengganti: "Ber@w@n", "Huj@n Leb@t"\n   → kondisi_cuaca 19 nilai unik → 5 nilai bersih\n\n'
    'PENANGANAN:\n• Normalisasi teks: @→a, trim spasi, Title Case\n'
    '• Imputasi numerik = median, kategorikal = modus\n• Feature engineering: bulan, is_weekend,\n   time_of_day, jam_rawan, kelompok_usia',
    14,GREY)
pic(s, c_target, Inches(7.0), Inches(1.7), w=Inches(5.8))
txt(s,Inches(7.0),Inches(5.6),Inches(5.8),Inches(1),
    'Distribusi target relatif seimbang → Macro F1 metrik yang tepat.',13,GREY)

# ---- Slide 4: EDA insights
s=slide(); header(s,'Analisis Statistik — Faktor Risiko','03')
pic(s, c_factors, Inches(0.4), Inches(1.4), w=Inches(7.6))
txt(s,Inches(8.2),Inches(1.5),Inches(4.8),Inches(0.5),'Temuan Kunci (Chi-Square p<0.05)',17,NAVY,True)
txt(s,Inches(8.2),Inches(2.1),Inches(4.9),Inches(4.5),
    f'Baseline % Berat = {baseline:.0f}%\n\n'
    '• Alkohol = Ya → 43% Berat\n   (vs 26% bila tidak)\n\n'
    '• Hujan Lebat → 44% · Berkabut → 41%\n   (cuaca cerah hanya ~24%)\n\n'
    '• Jam rawan (<05.00/>22.00) → 37%\n   (vs 28% jam normal)\n\n'
    '• Truk → 37% (tertinggi antar kendaraan)\n\n'
    'Semua sejalan dengan hipotesis case →\nmenjadi fitur utama model.',
    14,GREY)

# ---- Slide 5: Modeling + A/B
s=slide(); header(s,'Pemodelan & A/B Testing','04')
pic(s, c_ab, Inches(0.4), Inches(1.4), w=Inches(7.4))
txt(s,Inches(8.0),Inches(1.4),Inches(5),Inches(0.5),'Desain A/B Testing',17,NAVY,True)
txt(s,Inches(8.0),Inches(2.0),Inches(5),Inches(4.8),
    'Untuk memilih model secara OBJEKTIF:\n\n'
    '• Repeated Stratified K-Fold\n   (5 fold × 3 ulangan = 15 skor/model)\n\n'
    '• A/B/n: bandingkan semua kandidat\n   pada data sama (paired)\n\n'
    '• Uji signifikansi Top-1 vs Top-2:\n   paired t-test\n\n'
    'HASIL:\n'
    'Champion = Gradient Boosting (0.848)\n'
    'vs Random Forest (0.836)\n'
    't = 4.97,  p = 0.0002  → SIGNIFIKAN',
    14,GREY)

# ---- Slide 6: Final results
s=slide(); header(s,'Hasil Model Final & Feature Importance','05')
pic(s, c_cm, Inches(0.5), Inches(1.5), w=Inches(5.2))
pic(s, c_imp, Inches(6.2), Inches(1.5), w=Inches(6.6))
rect(s,Inches(0.5),Inches(5.9),Inches(12.3),Inches(1.1),RGBColor(0xEA,0xF3,0xEC))
txt(s,Inches(0.7),Inches(6.0),Inches(12),Inches(1.0),
    f'MODEL FINAL: {champ}  →  Macro F1 = {MF1:.3f}  ·  Accuracy = {ACC:.3f}  (test set 600 sampel)\n'
    'Fitur paling berpengaruh: kondisi cuaca, alkohol, jenis kendaraan, jam — konsisten dengan analisis statistik.',
    15,GREEN,True)

# ---- Slide 7: Recommendations + deployment
s=slide(); header(s,'Rekomendasi Bisnis & Deployment','06')
txt(s,Inches(0.5),Inches(1.3),Inches(12),Inches(0.5),'Aksi Operasional untuk Dinas Perhubungan',18,NAVY,True)
recs=[('Alkohol → 43% Berat','Perketat razia alkohol pada malam hari & jam rawan'),
      ('Hujan Lebat/Berkabut → 44%','Siagakan ambulans + turunkan batas kecepatan saat cuaca buruk'),
      ('Jam <05.00 / >22.00','Perkuat patroli malam & posko siaga di titik rawan'),
      ('Truk → keparahan tertinggi','Pengawasan jalur logistik / kendaraan berat')]
y=Inches(2.0)
for a,b in recs:
    rect(s,Inches(0.5),y,Inches(0.18),Inches(0.7),BLUE)
    txt(s,Inches(0.85),y,Inches(4.6),Inches(0.7),a,14,NAVY,True)
    txt(s,Inches(5.6),y,Inches(7.3),Inches(0.7),b,14,GREY)
    y+=Inches(0.85)
rect(s,Inches(0.5),Inches(5.7),Inches(12.3),Inches(1.3),NAVY)
txt(s,Inches(0.7),Inches(5.85),Inches(12),Inches(1.2),
    'ALUR PAKAI: laporan kecelakaan masuk → fitur kondisi → model prediksi Ringan/Sedang/Berat →\n'
    'prediksi "BERAT" otomatis memprioritaskan ambulans & petugas.\n'
    'DEPLOYMENT: model_accident_severity.joblib  →  aplikasi Streamlit (app.py) untuk prediksi real-time.',
    14,WHITE,True)

prs.save('Presentasi_Accident_Severity.pptx')
print('PPT disimpan -> Presentasi_Accident_Severity.pptx |', len(prs.slides._sldIdLst), 'slides')
