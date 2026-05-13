import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, classification_report, confusion_matrix)
import pickle

# 1. LOAD DATA & MODELS
train = pd.read_csv('outputs/train_features.csv')
test  = pd.read_csv('outputs/test_features.csv')

X_train = train.drop(columns=['LABEL'])
y_train = train['LABEL']
X_test  = test.drop(columns=['LABEL'])
y_test  = test['LABEL']

with open('outputs/lr_model.pkl', 'rb') as f:
    lr = pickle.load(f)
with open('outputs/rf_model.pkl', 'rb') as f:
    rf = pickle.load(f)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print(f"Train: {X_train.shape} | Test: {X_test.shape}")
print(f"Test labels: ACCEPT={y_test.sum()} | REJECT={(y_test==0).sum()}")
print(f"Note: 30 test samples — 1 sample difference = ~3.3% metric change\n")

# 2. ROUND 1 — ALL FEATURES
print("=" * 65)
print("  ROUND 1 — ALL FEATURES")
print("=" * 65)

results_r1 = {}

for name, model in [("Logistic Regression", lr), ("Random Forest", rf)]:
    train_preds = model.predict(X_train)
    test_preds  = model.predict(X_test)

    train_f1 = f1_score(y_train, train_preds)
    test_f1  = f1_score(y_test,  test_preds)
    test_acc = accuracy_score(y_test, test_preds)
    gap      = train_f1 - test_f1

    results_r1[name] = {
        'test_f1': test_f1,
        'test_acc': test_acc,
        'gap': gap
    }

    print(f"\n{name}:")
    print(f"   Train F1  : {train_f1:.4f}")
    print(f"   Test  F1  : {test_f1:.4f}")
    print(f"   Test  Acc : {test_acc:.4f}")
    print(f"   Gap       : {gap:.4f}  {'⚠️  OVERFITTING!' if gap > 0.10 else '✅ OK'}")
    print(f"\n{classification_report(y_test, test_preds, target_names=['REJECT','ACCEPT'])}")

    cm = confusion_matrix(y_test, test_preds)
    print(f"   Confusion Matrix:")
    print(f"                  Pred REJECT  Pred ACCEPT")
    print(f"   Real REJECT        {cm[0][0]:<12}  {cm[0][1]}")
    print(f"   Real ACCEPT        {cm[1][0]:<12}  {cm[1][1]}")

# 3. FEATURE IMPORTANCE
print("\n" + "=" * 65)
print("  FEATURE IMPORTANCE")
print("=" * 65)

rf_imp = pd.Series(
    rf.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

lr_imp = pd.Series(
    np.abs(lr.coef_[0]),
    index=X_train.columns
).sort_values(ascending=False)

print("\nTop 15 — Random Forest:")
for feat, score in rf_imp.head(15).items():
    bar = "█" * int(score * 400)
    print(f"  {feat:<35} {score:.4f}  {bar}")

print(f"\nTop 10 — Logistic Regression (|coef|):")
for feat, score in lr_imp.head(10).items():
    print(f"  {feat:<35} {score:.4f}")

# 4. FEATURE SELECTION — RF + LR intersection
CUMULATIVE_THRESHOLD = 0.85
LR_QUANTILE          = 0.30

rf_cumulative  = rf_imp.cumsum() / rf_imp.sum()
rf_candidates  = set(rf_imp[rf_cumulative <= CUMULATIVE_THRESHOLD].index)

lr_threshold   = lr_imp.quantile(LR_QUANTILE)
lr_candidates  = set(lr_imp[lr_imp >= lr_threshold].index)

selected = list(rf_candidates & lr_candidates)

if len(selected) < 8:
    print(f"\nIntersection too small ({len(selected)}), using RF top-8.")
    selected = rf_imp.head(8).index.tolist()

if len(selected) > 20:
    print(f"\nToo many features ({len(selected)}), capping at RF top-20.")
    selected = rf_imp.head(20).index.tolist()

print(f"\nFeature Selection Summary:")
print(f"   RF candidates  (cumsum <= {CUMULATIVE_THRESHOLD})  : {len(rf_candidates)}")
print(f"   LR candidates  (coef >= {LR_QUANTILE:.0%} quantile): {len(lr_candidates)}")
print(f"   Intersection   (selected)               : {len(selected)} / {len(rf_imp)}")
print(f"   Dropped                                 : {len(rf_imp) - len(selected)}")
print(f"\n   Selected features: {selected}")

X_train_sel = X_train[selected]
X_test_sel  = X_test[selected]

# 5. ROUND 2 — SELECTED FEATURES
print("\n" + "=" * 65)
print("  ROUND 2 — SELECTED FEATURES")
print("=" * 65)

lr_sel = LogisticRegression(
    C=0.2,
    solver='lbfgs',
    max_iter=1000,
    random_state=42,
    class_weight='balanced'
)

rf_sel = RandomForestClassifier(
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

print(f"\n{'MODEL':<25} {'CV F1':>8} {'Std':>8} {'Train F1':>9} " f"{'Test F1':>8} {'Test Acc':>9} {'Gap':>8}  Status")
print(f"{'-'*85}")

results_r2 = {}

for name, model in [("Logistic Regression", lr_sel), ("Random Forest", rf_sel)]:
    cv_scores = cross_val_score(model, X_train_sel, y_train, cv=skf, scoring='f1')
    model.fit(X_train_sel, y_train)

    train_f1 = f1_score(y_train, model.predict(X_train_sel))
    test_f1  = f1_score(y_test,  model.predict(X_test_sel))
    test_acc = accuracy_score(y_test, model.predict(X_test_sel))
    gap      = train_f1 - test_f1

    results_r2[name] = {
        'cv_f1': cv_scores.mean(),
        'test_f1': test_f1,
        'test_acc': test_acc,
        'gap': gap
    }

    status = '⚠️' if gap > 0.02 else '✅'
    print(f"{name:<25} {cv_scores.mean():>8.4f} {cv_scores.std():>8.4f} " f"{train_f1:>9.4f} {test_f1:>8.4f} {test_acc:>9.4f} {gap:>8.4f}  {status}")

    print(f"\n   {name} — Test Report:")
    print(classification_report(
        y_test, model.predict(X_test_sel),
        target_names=['REJECT', 'ACCEPT']
    ))

    cm = confusion_matrix(y_test, model.predict(X_test_sel))
    print(f"   Confusion Matrix:")
    print(f"                  Pred REJECT  Pred ACCEPT")
    print(f"   Real REJECT        {cm[0][0]:<12}  {cm[0][1]}")
    print(f"   Real ACCEPT        {cm[1][0]:<12}  {cm[1][1]}")

# 6. FINAL MODEL SELECTION
print("\n" + "=" * 50)
print("  FINAL MODEL SELECTION")
print("=" * 50)

candidates = []
for name, model in [("Logistic Regression", lr_sel), ("Random Forest", rf_sel)]:
    r = results_r2[name]
    if r['gap'] <= 0.10:
        candidates.append((name, model, r))

if not candidates:
    print("No model passed gap threshold — selecting lowest gap model.")
    candidates = [
        ("Logistic Regression", lr_sel, results_r2["Logistic Regression"]),
        ("Random Forest", rf_sel, results_r2["Random Forest"])
    ]

# Sort by CV F1 descending
candidates.sort(key=lambda x: x[2]['cv_f1'], reverse=True)
best_name, best_model, best_r = candidates[0]

print(f"\n  Best model : {best_name}")
print(f"  CV F1      : {best_r['cv_f1']:.4f}")
print(f"  Test F1    : {best_r['test_f1']:.4f}")
print(f"  Test Acc   : {best_r['test_acc']:.4f}")
print(f"  Gap        : {best_r['gap']:.4f}  {'✅ healthy' if best_r['gap'] <= 0.10 else '⚠️ risky'}")

# 7. SAVE
with open('outputs/lr_model_selected.pkl', 'wb') as f:
    pickle.dump(lr_sel, f)
with open('outputs/rf_model_selected.pkl', 'wb') as f:
    pickle.dump(rf_sel, f)
with open('outputs/selected_features.pkl', 'wb') as f:
    pickle.dump(selected, f)

print(f"\n✅ Saved:")
print(f"   outputs/lr_model_selected.pkl")
print(f"   outputs/rf_model_selected.pkl")
print(f"   outputs/selected_features.pkl")
print(f"\nNote: 30 test samples — metrics have high variance.")
print(f"CV F1 is the more reliable performance indicator.")