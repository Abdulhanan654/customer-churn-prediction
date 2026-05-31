"""
STEP 4: Model Training & Evaluation
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc, ConfusionMatrixDisplay)
from xgboost import XGBClassifier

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

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test  = pd.read_csv(DATA_DIR / "X_test.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").values.ravel()
y_test  = pd.read_csv(DATA_DIR / "y_test.csv").values.ravel()

print("=" * 60)
print(" STEP 4: MODEL TRAINING & EVALUATION")
print("=" * 60)
print(f"\nTraining samples : {len(X_train)}")
print(f"Test samples     : {len(X_test)}")

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree':       DecisionTreeClassifier(max_depth=6, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost':             XGBClassifier(n_estimators=100, random_state=42,
                                         eval_metric='logloss', verbosity=0),
}

results = {}
print("\n" + "=" * 60)
print(" MODEL PERFORMANCE SUMMARY")
print("=" * 60)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]
    acc         = accuracy_score(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    roc_auc     = auc(fpr, tpr)
    results[name] = {'model': model, 'y_pred': y_pred, 'y_pred_prob': y_pred_prob,
                     'accuracy': acc, 'auc': roc_auc, 'fpr': fpr, 'tpr': tpr}
    print(f"\n🔹 {name}")
    print(f"   Accuracy : {acc*100:.2f}%   |   AUC : {roc_auc:.4f}")
    report = classification_report(y_test, y_pred, target_names=['Not Churned', 'Churned'])
    print('\n'.join('   ' + line for line in report.split('\n')))

best_name = max(results, key=lambda k: results[k]['auc'])
print(f"\n Best Model by AUC: {best_name}")

# Chart 7: Model Comparison
colors = ['#4ecdc4', '#ff6b6b', '#a78bfa', '#fbbf24']
names = list(results.keys())
accs  = [results[n]['accuracy'] * 100 for n in names]
aucs  = [results[n]['auc'] for n in names]
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('Model Comparison – Accuracy & AUC', fontsize=15, color='white', fontweight='bold')
for ax, vals, title, fmt in zip(axes, [accs, aucs], ['Accuracy (%)', 'AUC Score'], ['{:.1f}%', '{:.3f}']):
    bars = ax.bar(names, vals, color=colors, edgecolor='#0f1117', width=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                fmt.format(v), ha='center', va='bottom', color='white', fontsize=10)
    ax.set_title(title, color='white')
    ax.set_xticklabels(names, rotation=15, ha='right', fontsize=9)
    ax.set_ylim(min(vals)*0.95, max(vals)*1.06)
    ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "chart7_model_comparison.png", dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("\n Chart 7 saved")

# Chart 8: ROC Curves
fig, ax = plt.subplots(figsize=(9, 7))
fig.patch.set_facecolor('#0f1117'); ax.set_facecolor('#1a1d27')
ax.plot([0,1],[0,1],'--', color='#555', linewidth=1, label='Random (AUC=0.50)')
for (name, res), color in zip(results.items(), colors):
    ax.plot(res['fpr'], res['tpr'], color=color, linewidth=2,
            label=f"{name} (AUC={res['auc']:.3f})")
ax.set_title('ROC Curves – All Models', fontsize=15, color='white', fontweight='bold')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.legend(facecolor='#1a1d27', labelcolor='white', fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "chart8_roc_curves.png", dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(" Chart 8 saved")

# Chart 9: Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 6))
fig.patch.set_facecolor('#0f1117'); ax.set_facecolor('#1a1d27')
cm = confusion_matrix(y_test, results[best_name]['y_pred'])
disp = ConfusionMatrixDisplay(cm, display_labels=['Not Churned', 'Churned'])
disp.plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title(f'Confusion Matrix – {best_name}', fontsize=13, color='white', fontweight='bold')
for text in ax.texts: text.set_color('white')
plt.tight_layout()
plt.savefig(CHARTS_DIR / "chart9_confusion_matrix.png", dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(" Chart 9 saved")

# Chart 10: Feature Importance
rf_model = results['Random Forest']['model']
feat_imp  = pd.Series(rf_model.feature_importances_, index=X_train.columns)
feat_imp  = feat_imp.sort_values(ascending=True).tail(15)
fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor('#0f1117'); ax.set_facecolor('#1a1d27')
ax.barh(feat_imp.index, feat_imp.values,
        color=sns.color_palette('cool', len(feat_imp)), edgecolor='#0f1117')
ax.set_title('Feature Importance – Random Forest (Top 15)',
             fontsize=14, color='white', fontweight='bold')
ax.set_xlabel('Importance Score')
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "chart10_feature_importance.png", dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print(" Chart 10 saved")

print(f"\n All done! Best model: {best_name} (AUC={results[best_name]['auc']:.4f})")
