import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os

os.makedirs('outputs', exist_ok=True)

plt.rcParams.update({
    'figure.facecolor':  '#0c0f1a',
    'axes.facecolor':    '#131728',
    'axes.edgecolor':    '#1e2540',
    'text.color':        '#e8e4d8',
    'axes.labelcolor':   '#e8e4d8',
    'xtick.color':       '#6b7280',
    'ytick.color':       '#6b7280',
    'grid.color':        '#1e2540',
    'font.family':       'sans-serif',
})

train = pd.read_csv('outputs/train_features.csv')
test  = pd.read_csv('outputs/test_features.csv')

X_train = train.drop(columns=['LABEL'])
y_train = train['LABEL']
X_test  = test.drop(columns=['LABEL'])
y_test  = test['LABEL']

with open('outputs/lr_model_selected.pkl', 'rb') as f:
    lr = pickle.load(f)
with open('outputs/rf_model_selected.pkl', 'rb') as f:
    rf = pickle.load(f)
with open('outputs/selected_features.pkl', 'rb') as f:
    selected = pickle.load(f)

X_train_sel = X_train[selected]
X_test_sel  = X_test[selected]

rf_imp = pd.Series(
    rf.feature_importances_,
    index=selected
).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(12, 7))
fig.patch.set_facecolor('#0c0f1a')

colors = ['#c9a84c' if not i.startswith('tfidf_') else '#7b68ee'
          for i in rf_imp.index]

bars = ax.barh(range(len(rf_imp)), rf_imp.values[::-1], color=colors[::-1])
ax.set_yticks(range(len(rf_imp)))
ax.set_yticklabels(
    [i.replace('tfidf_', '').replace('_', ' ') for i in rf_imp.index[::-1]],
    fontsize=11
)
ax.set_title('Random Forest — Feature Importance (Selected Features)',
             color='#c9a84c', fontsize=14, pad=15, fontweight='bold')
ax.set_xlabel('Importance Score', fontsize=11)

gold_patch = mpatches.Patch(color='#c9a84c', label='Structured Feature')
purp_patch = mpatches.Patch(color='#7b68ee', label='TF-IDF Feature')
ax.legend(handles=[gold_patch, purp_patch],
          facecolor='#131728', edgecolor='#1e2540',
          labelcolor='#e8e4d8', fontsize=10)

for i, (val, bar) in enumerate(zip(rf_imp.values[::-1], bars)):
    ax.text(val + 0.002, i, f'{val:.4f}',
            va='center', ha='left', fontsize=9, color='#e8e4d8')

plt.tight_layout()
plt.savefig('outputs/feature_importance_rf.png', dpi=150,
            bbox_inches='tight', facecolor='#0c0f1a')
plt.close()
print("✅ outputs/feature_importance_rf.png kaydedildi")

lr_coef = pd.Series(
    lr.coef_[0],
    index=selected
).sort_values()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor('#0c0f1a')
fig.suptitle('Logistic Regression — Feature Coefficients',
             color='#c9a84c', fontsize=14, fontweight='bold')

reject_coef = lr_coef.head(8)
ax1.barh(range(len(reject_coef)), reject_coef.values, color='#e74c3c')
ax1.set_yticks(range(len(reject_coef)))
ax1.set_yticklabels(
    [i.replace('tfidf_', '').replace('_', ' ') for i in reject_coef.index],
    fontsize=10
)
ax1.set_title('→ REJECT direction', color='#e74c3c', fontsize=12)
ax1.set_xlabel('Coefficient', fontsize=10)
ax1.axvline(x=0, color='#6b7280', linewidth=0.8, linestyle='--')

accept_coef = lr_coef.tail(8)[::-1]
ax2.barh(range(len(accept_coef)), accept_coef.values[::-1], color='#2ecc71')
ax2.set_yticks(range(len(accept_coef)))
ax2.set_yticklabels(
    [i.replace('tfidf_', '').replace('_', ' ') for i in accept_coef.index[::-1]],
    fontsize=10
)
ax2.set_title('→ ACCEPT direction', color='#2ecc71', fontsize=12)
ax2.set_xlabel('Coefficient', fontsize=10)
ax2.axvline(x=0, color='#6b7280', linewidth=0.8, linestyle='--')

plt.tight_layout()
plt.savefig('outputs/feature_importance_lr.png', dpi=150,
            bbox_inches='tight', facecolor='#0c0f1a')
plt.close()
print("✅ outputs/feature_importance_lr.png kaydedildi")

from sklearn.metrics import confusion_matrix

y_pred_lr = lr.predict(X_test_sel)
y_pred_rf = rf.predict(X_test_sel)

def plot_cm(y_true, y_pred, title, save_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor('#0c0f1a')

    sns.heatmap(
        cm, annot=True, fmt='d', ax=ax,
        cmap=sns.color_palette("YlOrBr", as_cmap=True),
        linewidths=1, linecolor='#0c0f1a',
        xticklabels=['REJECT', 'ACCEPT'],
        yticklabels=['REJECT', 'ACCEPT'],
        annot_kws={'size': 20, 'weight': 'bold', 'color': '#0c0f1a'}
    )

    ax.set_title(title, color='#c9a84c', fontsize=13, pad=15, fontweight='bold')
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('Actual', fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0c0f1a')
    plt.close()
    print(f"✅ {save_path} kaydedildi")

plot_cm(y_test, y_pred_lr,
        'Logistic Regression\nConfusion Matrix (Round 2)',
        'outputs/confusion_matrix_lr.png')

plot_cm(y_test, y_pred_rf,
        'Random Forest\nConfusion Matrix (Round 2)',
        'outputs/confusion_matrix_rf.png')

print("\n✅ Tüm görseller outputs/ klasörüne kaydedildi!")
print("\nDosyalar:")
print("   outputs/feature_importance_rf.png")
print("   outputs/feature_importance_lr.png")
print("   outputs/confusion_matrix_lr.png")
print("   outputs/confusion_matrix_rf.png")