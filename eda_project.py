"""
Exploratory Data Analysis (EDA) Project
========================================
Dataset  : healthcare_dataset.csv (55,500 patient records)
Libraries: Pandas, Matplotlib, Seaborn, Scipy
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

BG     = '#0F1923'
AX_BG  = '#1A2535'
TC     = '#E8EDF2'
PALETTE = ['#2EC4B6', '#FF6B6B', '#FFE66D', '#A8DADC', '#457B9D', '#1D3557']

def style(ax, title):
    ax.set_facecolor(AX_BG)
    ax.tick_params(colors=TC, labelsize=9)
    ax.xaxis.label.set_color(TC)
    ax.yaxis.label.set_color(TC)
    ax.set_title(title, fontsize=11, fontweight='bold', color=TC, pad=8)
    for sp in ax.spines.values(): sp.set_edgecolor('#2A3A50')
    ax.grid(color='#2A3A50', linestyle='--', alpha=0.4)

# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & PREPARE
# ══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv('healthcare_dataset.csv')
df['Name']              = df['Name'].str.title()
df.drop_duplicates(inplace=True)
df['Billing Amount']    = df['Billing Amount'].abs()
df['Date of Admission'] = pd.to_datetime(df['Date of Admission'])
df['Discharge Date']    = pd.to_datetime(df['Discharge Date'])
df['Length of Stay']    = (df['Discharge Date'] - df['Date of Admission']).dt.days
df['Admission Month']   = df['Date of Admission'].dt.month
df['Admission Year']    = df['Date of Admission'].dt.year
df['Age Group']         = pd.cut(df['Age'], bins=[12,30,45,60,75,90],
                                  labels=['13-30','31-45','46-60','61-75','76+'])

# ══════════════════════════════════════════════════════════════════════════════
# 2. STATISTICAL SUMMARY (printed report)
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 62)
print("   EXPLORATORY DATA ANALYSIS — HEALTHCARE DATASET")
print("=" * 62)

print("\n── 1. DATASET OVERVIEW ──────────────────────────────────────")
print(f"   Rows              : {len(df):,}")
print(f"   Columns           : {df.shape[1]}")
print(f"   Missing values    : {df.isnull().sum().sum()}")
print(f"   Date range        : {df['Date of Admission'].min().date()} → {df['Date of Admission'].max().date()}")

print("\n── 2. NUMERIC SUMMARY ───────────────────────────────────────")
num_cols = ['Age','Billing Amount','Length of Stay','Room Number']
print(df[num_cols].describe().round(2).to_string())

print("\n── 3. CATEGORICAL SUMMARY ───────────────────────────────────")
cat_cols = ['Gender','Medical Condition','Admission Type',
            'Test Results','Insurance Provider','Medication']
for col in cat_cols:
    top = df[col].value_counts()
    print(f"\n   {col}:")
    for val, cnt in top.items():
        print(f"     {val:<22}: {cnt:>6,}  ({cnt/len(df)*100:.1f}%)")

print("\n── 4. CORRELATION INSIGHTS ──────────────────────────────────")
corr = df[num_cols].corr()
for i in range(len(num_cols)):
    for j in range(i+1, len(num_cols)):
        r = corr.iloc[i, j]
        if abs(r) > 0.05:
            print(f"   {num_cols[i]} ↔ {num_cols[j]} : r = {r:.3f}")

print("\n── 5. KEY FINDINGS ──────────────────────────────────────────")
print(f"   Highest avg billing condition : {df.groupby('Medical Condition')['Billing Amount'].mean().idxmax()}")
print(f"   Longest avg stay condition    : {df.groupby('Medical Condition')['Length of Stay'].mean().idxmax()}")
print(f"   Most common admission type    : {df['Admission Type'].value_counts().idxmax()}")
print(f"   Most prescribed medication    : {df['Medication'].value_counts().idxmax()}")
print(f"   Peak admission month          : {df['Admission Month'].value_counts().idxmax()} (month number)")
print("=" * 62)

# ══════════════════════════════════════════════════════════════════════════════
# 3. EDA DASHBOARD (Page 1 — Distributions & Patterns)
# ══════════════════════════════════════════════════════════════════════════════
fig1 = plt.figure(figsize=(20, 16), facecolor=BG)
fig1.suptitle('📊  EDA Dashboard — Page 1: Distributions & Patterns',
              fontsize=22, color='white', fontweight='bold', y=0.98)
gs1 = gridspec.GridSpec(3, 3, figure=fig1, hspace=0.50, wspace=0.38)

# Chart 1: Age Distribution by Gender
ax = fig1.add_subplot(gs1[0, 0])
for i, (gender, grp) in enumerate(df.groupby('Gender')['Age']):
    ax.hist(grp, bins=25, alpha=0.7, color=PALETTE[i], label=gender, edgecolor=BG)
ax.legend(fontsize=8, facecolor=AX_BG, labelcolor=TC)
style(ax, 'Age Distribution by Gender')
ax.set_xlabel('Age'); ax.set_ylabel('Count')

# Chart 2: Billing Amount Distribution
ax = fig1.add_subplot(gs1[0, 1])
ax.hist(df['Billing Amount'], bins=35, color=PALETTE[0], edgecolor=BG, alpha=0.9)
ax.axvline(df['Billing Amount'].mean(),   color=PALETTE[1], lw=2, linestyle='--', label=f"Mean: ${df['Billing Amount'].mean():,.0f}")
ax.axvline(df['Billing Amount'].median(), color=PALETTE[2], lw=2, linestyle=':',  label=f"Median: ${df['Billing Amount'].median():,.0f}")
ax.legend(fontsize=8, facecolor=AX_BG, labelcolor=TC)
style(ax, 'Billing Amount Distribution')
ax.set_xlabel('Billing ($)'); ax.set_ylabel('Count')

# Chart 3: Length of Stay Distribution
ax = fig1.add_subplot(gs1[0, 2])
ax.hist(df['Length of Stay'], bins=30, color=PALETTE[3], edgecolor=BG, alpha=0.9)
ax.axvline(df['Length of Stay'].mean(), color=PALETTE[1], lw=2, linestyle='--',
           label=f"Mean: {df['Length of Stay'].mean():.1f}d")
ax.legend(fontsize=8, facecolor=AX_BG, labelcolor=TC)
style(ax, 'Length of Stay Distribution')
ax.set_xlabel('Days'); ax.set_ylabel('Count')

# Chart 4: Avg Billing by Medical Condition & Gender
ax = fig1.add_subplot(gs1[1, :2])
pivot_bg = df.groupby(['Medical Condition','Gender'])['Billing Amount'].mean().unstack()
x   = np.arange(len(pivot_bg))
w   = 0.35
ax.bar(x - w/2, pivot_bg['Female'], w, label='Female', color=PALETTE[0], edgecolor=BG)
ax.bar(x + w/2, pivot_bg['Male'],   w, label='Male',   color=PALETTE[1], edgecolor=BG)
ax.set_xticks(x); ax.set_xticklabels(pivot_bg.index, rotation=15, color=TC)
ax.legend(fontsize=9, facecolor=AX_BG, labelcolor=TC)
style(ax, 'Avg Billing by Condition & Gender')
ax.set_ylabel('Avg Billing ($)')

# Chart 5: Test Results by Condition
ax = fig1.add_subplot(gs1[1, 2])
ct = df.groupby(['Medical Condition','Test Results']).size().unstack(fill_value=0)
ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
bottom = np.zeros(len(ct_pct))
for i, col in enumerate(ct_pct.columns):
    ax.bar(range(len(ct_pct)), ct_pct[col], bottom=bottom,
           label=col, color=PALETTE[i], edgecolor=BG)
    bottom += ct_pct[col].values
ax.set_xticks(range(len(ct_pct)))
ax.set_xticklabels(ct_pct.index, rotation=20, fontsize=8, color=TC)
ax.legend(fontsize=7, facecolor=AX_BG, labelcolor=TC)
style(ax, 'Test Results % by Condition')
ax.set_ylabel('%')

# Chart 6: Monthly Admissions Trend
ax = fig1.add_subplot(gs1[2, :2])
monthly = df.groupby(['Admission Year','Admission Month']).size().reset_index(name='Count')
for i, (yr, grp) in enumerate(monthly.groupby('Admission Year')):
    ax.plot(grp['Admission Month'], grp['Count'], marker='o',
            color=PALETTE[i % len(PALETTE)], label=str(yr), linewidth=2, markersize=5)
ax.legend(fontsize=8, facecolor=AX_BG, labelcolor=TC)
ax.set_xticks(range(1,13))
ax.set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun',
                    'Jul','Aug','Sep','Oct','Nov','Dec'], color=TC, fontsize=8)
style(ax, 'Monthly Admissions Trend by Year')
ax.set_ylabel('Admissions')

# Chart 7: Medication Usage
ax = fig1.add_subplot(gs1[2, 2])
med = df['Medication'].value_counts()
ax.pie(med, labels=med.index, autopct='%1.1f%%',
       colors=PALETTE[:len(med)], startangle=90,
       wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=2),
       pctdistance=0.75, textprops={'color': TC, 'fontsize': 9})
ax.set_facecolor(AX_BG)
ax.set_title('Medication Distribution', fontsize=11, fontweight='bold', color=TC)

plt.savefig('eda_page1.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("\n✅  Page 1 saved → eda_page1.png")

# ══════════════════════════════════════════════════════════════════════════════
# 4. EDA DASHBOARD (Page 2 — Correlations & Deep Insights)
# ══════════════════════════════════════════════════════════════════════════════
fig2 = plt.figure(figsize=(20, 16), facecolor=BG)
fig2.suptitle('📊  EDA Dashboard — Page 2: Correlations & Deep Insights',
              fontsize=22, color='white', fontweight='bold', y=0.98)
gs2 = gridspec.GridSpec(3, 3, figure=fig2, hspace=0.50, wspace=0.38)

# Chart 1: Correlation Heatmap
ax = fig2.add_subplot(gs2[0, :2])
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
corr_df = df[['Age','Billing Amount','Length of Stay','Room Number']].copy()
corr_df['Gender']            = le.fit_transform(df['Gender'])
corr_df['Medical Condition'] = le.fit_transform(df['Medical Condition'])
corr_df['Admission Type']    = le.fit_transform(df['Admission Type'])
corr_df['Test Results']      = le.fit_transform(df['Test Results'])
corr_df['Medication']        = le.fit_transform(df['Medication'])
corr_matrix = corr_df.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', ax=ax,
            mask=mask, linewidths=0.5, annot_kws={'size': 9},
            vmin=-1, vmax=1)
ax.set_facecolor(AX_BG); ax.tick_params(colors=TC, labelsize=8)
ax.set_title('Correlation Matrix (All Features)', fontsize=11, fontweight='bold', color=TC)

# Chart 2: Billing by Insurance Provider (Violin)
ax = fig2.add_subplot(gs2[0, 2])
ins_list = df['Insurance Provider'].unique()
data_v = [df[df['Insurance Provider']==ins]['Billing Amount'].values for ins in ins_list]
vp = ax.violinplot(data_v, showmedians=True)
for i, pc in enumerate(vp['bodies']):
    pc.set_facecolor(PALETTE[i % len(PALETTE)]); pc.set_alpha(0.8)
vp['cmedians'].set_color(TC); vp['cbars'].set_color(TC)
vp['cmins'].set_color(TC); vp['cmaxes'].set_color(TC)
ax.set_xticks(range(1, len(ins_list)+1))
ax.set_xticklabels([i.replace(' ','\n') for i in ins_list], fontsize=7, color=TC)
style(ax, 'Billing by Insurance (Violin)')
ax.set_ylabel('Billing ($)')

# Chart 3: Age vs Billing Scatter
ax = fig2.add_subplot(gs2[1, 0])
sample = df.sample(2000, random_state=42)
colors_s = [PALETTE[0] if r=='Normal' else PALETTE[1] if r=='Abnormal'
            else PALETTE[2] for r in sample['Test Results']]
ax.scatter(sample['Age'], sample['Billing Amount'], c=colors_s, alpha=0.4, s=15)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=PALETTE[0], label='Normal'),
                   Patch(color=PALETTE[1], label='Abnormal'),
                   Patch(color=PALETTE[2], label='Inconclusive')],
          fontsize=7, facecolor=AX_BG, labelcolor=TC)
style(ax, 'Age vs Billing (by Test Result)')
ax.set_xlabel('Age'); ax.set_ylabel('Billing ($)')

# Chart 4: Length of Stay by Age Group
ax = fig2.add_subplot(gs2[1, 1])
age_stay = df.groupby('Age Group')['Length of Stay'].mean()
bars = ax.bar(age_stay.index, age_stay.values, color=PALETTE[:len(age_stay)], edgecolor=BG)
for bar, val in zip(bars, age_stay.values):
    ax.text(bar.get_x()+bar.get_width()/2, val+0.1, f'{val:.1f}d',
            ha='center', color=TC, fontsize=9, fontweight='bold')
style(ax, 'Avg Length of Stay by Age Group')
ax.set_xlabel('Age Group'); ax.set_ylabel('Days')

# Chart 5: Admission Type by Condition
ax = fig2.add_subplot(gs2[1, 2])
at = df.groupby(['Medical Condition','Admission Type']).size().unstack(fill_value=0)
at_pct = at.div(at.sum(axis=1), axis=0) * 100
bottom = np.zeros(len(at_pct))
for i, col in enumerate(at_pct.columns):
    ax.barh(range(len(at_pct)), at_pct[col], left=bottom,
            label=col, color=PALETTE[i], edgecolor=BG)
    bottom += at_pct[col].values
ax.set_yticks(range(len(at_pct)))
ax.set_yticklabels(at_pct.index, fontsize=8, color=TC)
ax.legend(fontsize=7, facecolor=AX_BG, labelcolor=TC)
style(ax, 'Admission Type % by Condition')
ax.set_xlabel('%')

# Chart 6: Billing Over Time (trend)
ax = fig2.add_subplot(gs2[2, :2])
monthly_bill = df.groupby(['Admission Year','Admission Month'])['Billing Amount'].mean().reset_index()
for i, (yr, grp) in enumerate(monthly_bill.groupby('Admission Year')):
    ax.plot(grp['Admission Month'], grp['Billing Amount'], marker='s',
            color=PALETTE[i % len(PALETTE)], label=str(yr), linewidth=2, markersize=5)
ax.legend(fontsize=8, facecolor=AX_BG, labelcolor=TC)
ax.set_xticks(range(1,13))
ax.set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun',
                    'Jul','Aug','Sep','Oct','Nov','Dec'], color=TC, fontsize=8)
style(ax, 'Avg Monthly Billing Trend by Year')
ax.set_ylabel('Avg Billing ($)')

# Chart 7: Key Statistical Findings
ax = fig2.add_subplot(gs2[2, 2])
ax.set_facecolor(AX_BG); ax.axis('off')
ax.set_title('Statistical Summary', fontsize=11, fontweight='bold', color=TC)
findings = [
    ("Avg Age",         f"{df['Age'].mean():.1f} yrs"),
    ("Age Std Dev",     f"±{df['Age'].std():.1f} yrs"),
    ("Avg Billing",     f"${df['Billing Amount'].mean():,.0f}"),
    ("Billing Std Dev", f"±${df['Billing Amount'].std():,.0f}"),
    ("Avg Stay",        f"{df['Length of Stay'].mean():.1f} days"),
    ("Skewness(Bill)",  f"{df['Billing Amount'].skew():.3f}"),
]
for i, (label, val) in enumerate(findings):
    y_pos = 0.88 - i * 0.15
    ax.text(0.05, y_pos, label, transform=ax.transAxes, color='#8899AA', fontsize=9)
    ax.text(0.95, y_pos, val,   transform=ax.transAxes,
            color=PALETTE[i % len(PALETTE)], fontsize=10,
            fontweight='bold', ha='right')

plt.savefig('eda_page2.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("✅  Page 2 saved → eda_page2.png")
print("\nEDA Complete! Open eda_page1.png and eda_page2.png to view.")
