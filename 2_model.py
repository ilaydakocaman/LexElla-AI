import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
import pickle

# 1. LOAD DATA
train = pd.read_csv('outputs/train_features.csv')

X_train = train.drop(columns=['LABEL'])
y_train = train['LABEL']

print(f"X_train: {X_train.shape}")
print(f"Label distribution → ACCEPT: {y_train.sum()} | REJECT: {(y_train==0).sum()}")
print(f"Class ratio: {y_train.mean():.2f} (0.5 = perfect balance)")

# 2. CROSS VALIDATION STRATEGY
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 3. LOGISTIC REGRESSION
lr = LogisticRegression(
    C=0.2,
    solver='lbfgs',
    max_iter=1000,
    random_state=42,
    class_weight='balanced'
)

lr_cv_f1  = cross_val_score(lr, X_train, y_train, cv=skf, scoring='f1')
lr_cv_acc = cross_val_score(lr, X_train, y_train, cv=skf, scoring='accuracy')

lr.fit(X_train, y_train)

lr_train_f1 = f1_score(y_train, lr.predict(X_train))
lr_gap      = lr_train_f1 - lr_cv_f1.mean()

print(f"\nLogistic Regression (C=0.2, L2, balanced):")
print(f"   CV F1 Scores    : {[round(s,4) for s in lr_cv_f1]}")
print(f"   CV F1 Mean      : {lr_cv_f1.mean():.4f}  (+/-{lr_cv_f1.std():.4f})")
print(f"   CV Accuracy     : {lr_cv_acc.mean():.4f}  (+/-{lr_cv_acc.std():.4f})")
print(f"   Train F1        : {lr_train_f1:.4f}")
print(f"   Gap (Train-CV)  : {lr_gap:.4f}  {'⚠️  OVERFITTING RISK' if lr_gap > 0.05 else '✅ OK'}")

n_nonzero = np.sum(np.abs(lr.coef_[0]) > 1e-3)
print(f"   Active features : {n_nonzero} / {X_train.shape[1]}")

# 4. RANDOM FOREST
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=5,
    min_samples_leaf=10,
    min_samples_split=15,
    max_features=0.5,
    max_samples=0.8,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

rf_cv_f1  = cross_val_score(rf, X_train, y_train, cv=skf, scoring='f1')
rf_cv_acc = cross_val_score(rf, X_train, y_train, cv=skf, scoring='accuracy')

rf.fit(X_train, y_train)

rf_train_f1 = f1_score(y_train, rf.predict(X_train))
rf_gap      = rf_train_f1 - rf_cv_f1.mean()

print(f"\nRandom Forest (depth=5, min_leaf=10, balanced):")
print(f"   CV F1 Scores    : {[round(s,4) for s in rf_cv_f1]}")
print(f"   CV F1 Mean      : {rf_cv_f1.mean():.4f}  (+/-{rf_cv_f1.std():.4f})")
print(f"   CV Accuracy     : {rf_cv_acc.mean():.4f}  (+/-{rf_cv_acc.std():.4f})")
print(f"   Train F1        : {rf_train_f1:.4f}")
print(f"   Gap (Train-CV)  : {rf_gap:.4f}  {'⚠️  OVERFITTING RISK' if rf_gap > 0.05 else '✅ OK'}")

# 5. COMPARE
print(f"\n{'='*72}")
print(f"{'MODEL':<25} {'CV F1':>8} {'Std':>8} {'Train F1':>9} {'Gap':>8}  Status")
print(f"{'-'*72}")
print(f"{'Logistic Regression':<25} {lr_cv_f1.mean():>8.4f} {lr_cv_f1.std():>8.4f} "
      f"{lr_train_f1:>9.4f} {lr_gap:>8.4f}  {'⚠️' if lr_gap > 0.05 else '✅'}")
print(f"{'Random Forest':<25} {rf_cv_f1.mean():>8.4f} {rf_cv_f1.std():>8.4f} "
      f"{rf_train_f1:>9.4f} {rf_gap:>8.4f}  {'⚠️' if rf_gap > 0.05 else '✅'}")
print(f"{'='*72}")
print(f"\nGap = Train F1 - CV F1 | <0.05 = healthy | >0.10 = serious overfitting")
print(f"Note: High CV std is expected with 120 samples — focus on gap and CV mean")

if rf_cv_f1.mean() >= lr_cv_f1.mean():
    print(f"\n✅ Winner: Random Forest")
else:
    print(f"\n✅ Winner: Logistic Regression")

# 6. SAVE
with open('outputs/lr_model.pkl', 'wb') as f:
    pickle.dump(lr, f)
with open('outputs/rf_model.pkl', 'wb') as f:
    pickle.dump(rf, f)

print(f"\n✅ Saved:")
print(f"   outputs/lr_model.pkl")
print(f"   outputs/rf_model.pkl")