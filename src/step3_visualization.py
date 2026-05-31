"""
STEP 3: Data Visualization
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# PROJECT PATH
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
CHARTS_DIR = BASE_DIR / "charts"
DATA_DIR.mkdir(exist_ok=True)
CHARTS_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    'figure.facecolor': '#0f1117', 'axes.facecolor': '#1a1d27',
    'axes.edgecolor': '#444', 'axes.labelcolor': '#ddd',
    'xtick.color': '#aaa', 'ytick.color': '#aaa',
    'text.color': '#eee', 'grid.color': '#2a2d3a',
})
CHURN_COLORS = ['#4ecdc4', '#ff6b6b']

df = pd.read_csv(DATA_DIR / "customer_churn.csv")

# Chart 1: Churn Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('Chart 1 – Churn Distribution', fontsize=16, color='white', fontweight='bold')
counts = df['Churn'].value_counts()
axes[0].pie(counts, labels=['Not Churned', 'Churned'], colors=CHURN_COLORS,
            autopct='%1.1f%%', startangle=90,
            textprops={'color': 'white', 'fontsize': 13},
            wedgeprops={'edgecolor': '#0f1117', 'linewidth': 2})
axes[0].set_title('Proportion', color='white')
bars = axes[1].bar(['Not Churned', 'Churned'], counts.values, color=CHURN_COLORS, width=0.5)
for bar, val in zip(bars, counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 str(val), ha='center', va='bottom', color='white', fontsize=12)
axes[1].set_title('Count', color='white')
axes[1].set_ylim(0, max(counts.values) * 1.15)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "chart1_churn_distribution.png", dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(" Chart 1 saved")

# Chart 2: Numerical Distributions
num_cols = ['Age', 'Tenure', 'MonthlyCharges', 'TotalCharges']
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('Chart 2 – Numerical Features vs Churn', fontsize=16, color='white', fontweight='bold')
for ax, col in zip(axes.flatten(), num_cols):
    for label, color in zip(['No', 'Yes'], CHURN_COLORS):
        data = df[df['Churn'] == label][col].dropna()
        ax.hist(data, bins=30, alpha=0.7, color=color, label=f'Churn={label}', edgecolor='none')
    ax.set_title(col, color='white', fontsize=13)
    ax.set_xlabel(col)
    ax.set_ylabel('Count')
    ax.legend(facecolor='#1a1d27', labelcolor='white')
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "chart2_numerical_distributions.png", dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(" Chart 2 saved")

# Chart 3: Categorical vs Churn
cat_cols = ['Contract', 'InternetService', 'PaymentMethod', 'OnlineSecurity', 'TechSupport', 'PaperlessBilling']
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('Chart 3 – Categorical Features vs Churn Rate', fontsize=16, color='white', fontweight='bold')
for ax, col in zip(axes.flatten(), cat_cols):
    ct = pd.crosstab(df[col], df['Churn'], normalize='index') * 100
    ct.plot(kind='bar', stacked=True, ax=ax, color=CHURN_COLORS, edgecolor='#0f1117')
    ax.set_title(col, color='white', fontsize=12)
    ax.set_xlabel('')
    ax.set_ylabel('Churn %')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha='right', fontsize=9)
    ax.legend(['No Churn', 'Churn'], facecolor='#1a1d27', labelcolor='white', fontsize=8)
    ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "chart3_categorical_vs_churn.png", dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(" Chart 3 saved")

# Chart 4: Correlation Heatmap
processed = pd.read_csv(DATA_DIR / "processed.csv")
fig, ax = plt.subplots(figsize=(16, 12))
fig.patch.set_facecolor('#0f1117')
ax.set_facecolor('#0f1117')
corr = processed.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(220, 20, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, annot=True, fmt='.2f',
            annot_kws={'size': 7}, linewidths=0.5, linecolor='#0f1117', ax=ax, vmin=-1, vmax=1)
ax.set_title('Chart 4 – Feature Correlation Heatmap', fontsize=16, color='white', fontweight='bold', pad=15)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "chart4_correlation_heatmap.png", dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(" Chart 4 saved")

# Chart 5: Box Plots
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('Chart 5 – Monthly & Total Charges vs Churn', fontsize=16, color='white', fontweight='bold')
for ax, col in zip(axes, ['MonthlyCharges', 'TotalCharges']):
    data_no  = df[df['Churn'] == 'No'][col].dropna()
    data_yes = df[df['Churn'] == 'Yes'][col].dropna()
    bp = ax.boxplot([data_no, data_yes], patch_artist=True,
                    medianprops={'color': 'white', 'linewidth': 2},
                    whiskerprops={'color': '#aaa'}, capprops={'color': '#aaa'},
                    flierprops={'markerfacecolor': '#aaa', 'markersize': 3})
    for patch, color in zip(bp['boxes'], CHURN_COLORS):
        patch.set_facecolor(color); patch.set_alpha(0.8)
    ax.set_xticklabels(['Not Churned', 'Churned'])
    ax.set_title(col, color='white', fontsize=13)
    ax.set_ylabel(col)
    ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "chart5_boxplots_charges.png", dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(" Chart 5 saved")

# Chart 6: Churn Rate by Tenure Group
df['TenureGroup'] = pd.cut(df['Tenure'].dropna(),
                           bins=[0, 12, 24, 36, 48, 72],
                           labels=['0-12m', '13-24m', '25-36m', '37-48m', '48m+'])
fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor('#0f1117'); ax.set_facecolor('#1a1d27')
tenure_churn = df.groupby('TenureGroup', observed=True)['Churn'].apply(
    lambda x: (x == 'Yes').sum() / len(x) * 100).reset_index()
tenure_churn.columns = ['TenureGroup', 'ChurnRate']
bars = ax.bar(tenure_churn['TenureGroup'].astype(str), tenure_churn['ChurnRate'],
              color=sns.color_palette('cool', len(tenure_churn)), edgecolor='#0f1117')
for bar, val in zip(bars, tenure_churn['ChurnRate']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{val:.1f}%', ha='center', va='bottom', color='white', fontsize=11)
ax.set_title('Chart 6 – Churn Rate by Tenure Group', fontsize=16, color='white', fontweight='bold')
ax.set_xlabel('Tenure Group'); ax.set_ylabel('Churn Rate (%)')
ax.set_ylim(0, max(tenure_churn['ChurnRate']) * 1.2)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "chart6_tenure_churn.png", dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(" Chart 6 saved")

print("\n All 6 charts saved!")
