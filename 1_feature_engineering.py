import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
import pickle
import os

TURKISH_STOP_WORDS = [
    've', 'bir', 'bu', 'da', 'de', 'ile', 'için', 'olan', 'olarak',
    'ki', 'en', 'çok', 'gibi', 'daha', 'ise', 'ya', 'veya', 'ancak',
    'fakat', 'hem', 'ne', 'mi', 'mu', 'mü', 'mı', 'her', 'hiç',
    'bile', 'kadar', 'sonra', 'önce', 'göre', 'üzere', 'karşı',
    'aynı', 'bazı', 'tüm', 'bütün', 'birçok', 'hiçbir', 'hangi',
    'nasıl', 'neden', 'çünkü', 'ama', 'yani', 'sadece', 'böyle',
    'şöyle', 'öyle', 'biz', 'siz', 'onlar', 'ben', 'sen', 'o',
    'olan', 'olup', 'olmak', 'olması', 'olmuş', 'olacak',
    'edilmiş', 'edilmesi', 'yapılan', 'yapılmış', 'tarafından',
    'itibaren', 'hakkında', 'ilişkin', 'dair', 'ait', 'başka',
    'diğer', 'ayrıca', 'oysa', 'halbuki', 'dahi', 'yalnız',
    'yalnızca', 'yine', 'tekrar', 'sırf', 'iken', 'olsa',
    'amacıyla', 'suretiyle', 'gereğince', 'uyarınca',
    'çerçevesinde', 'kapsamında', 'dahilinde'
]

# 1. LOAD DATA
train = pd.read_csv('data/train.csv')
test  = pd.read_csv('data/test.csv')

print(f"Train: {train.shape} | Test: {test.shape}")
print(f"Train labels: {train['LABEL'].value_counts().to_dict()}")
print(f"Test  labels: {test['LABEL'].value_counts().to_dict()}")

# 2. ENCODE LABEL
train['LABEL'] = train['LABEL'].map({'ACCEPT': 1, 'REJECT': 0})
test['LABEL']  = test['LABEL'].map({'ACCEPT': 1, 'REJECT': 0})

# 3. DROP ZERO-VARIANCE & ULTRA-SPARSE COLUMNS
DROP_COLS = [
    'UNANIMOUS', 'RELIABLE',
    'SENTENCE_REDUCTION', 'INTENT', 'EVIDENCE_REJECTED'
]

train = train.drop(columns=[c for c in DROP_COLS if c in train.columns])
test  = test.drop(columns=[c for c in DROP_COLS if c in test.columns])

dropped = [c for c in DROP_COLS if c in train.columns or c in test.columns]
print(f"\nDropped sparse/zero-variance columns: {DROP_COLS}")

# 4. ONE HOT ENCODING — CASE_TYPE only
train = pd.get_dummies(train, columns=['CASE_TYPE'])
test  = pd.get_dummies(test,  columns=['CASE_TYPE'])

train, test = train.align(test, join='left', axis=1, fill_value=0)
print(f"After OHE → Train: {train.shape} | Test: {test.shape}")

# 5. TF-IDF VECTORIZATION
tfidf = TfidfVectorizer(
    max_features=50,
    ngram_range=(1, 1),
    min_df=5,
    max_df=0.75,
    sublinear_tf=True,
    stop_words=TURKISH_STOP_WORDS
)

X_train_tfidf = tfidf.fit_transform(train['TEXT'])
X_test_tfidf  = tfidf.transform(test['TEXT'])

tfidf_cols     = [f'tfidf_{w}' for w in tfidf.get_feature_names_out()]
train_tfidf_df = pd.DataFrame(X_train_tfidf.toarray(), columns=tfidf_cols)
test_tfidf_df  = pd.DataFrame(X_test_tfidf.toarray(),  columns=tfidf_cols)

print(f"\nAfter TF-IDF → {len(tfidf_cols)} features selected")
print(f"Selected words: {list(tfidf.get_feature_names_out())}")

# 6. COMBINE ALL FEATURES
numeric_cols = [
    'LENGTH',
    'INSUFFICIENT_EXAMINATION',
    'EXPERT_WITNESS',
    'STATUTE_REFERENCE_COUNT',
    'APPEAL_COUNT',
    'REVERSAL',
    'PROCEDURAL_VIOLATION',
    'PRECEDENT_CITED',
    'EVIDENCE_COUNT'
]

ohe_cols = [c for c in train.columns if c.startswith('CASE_TYPE_')]

train_numeric = train[numeric_cols + ohe_cols].reset_index(drop=True)
train_final   = pd.concat([train_tfidf_df, train_numeric], axis=1)
train_final['LABEL'] = train['LABEL'].values

test_numeric = test[numeric_cols + ohe_cols].reset_index(drop=True)
test_final   = pd.concat([test_tfidf_df, test_numeric], axis=1)
test_final['LABEL'] = test['LABEL'].values

# 7. SCALE NUMERIC FEATURES
scaler = StandardScaler()
train_final[numeric_cols] = scaler.fit_transform(train_final[numeric_cols])
test_final[numeric_cols]  = scaler.transform(test_final[numeric_cols])

print(f"\nNumeric features scaled (StandardScaler — fit: train only)")

# 8. VARIANCE THRESHOLD — drop low-variance TF-IDF columns
tfidf_feature_cols = [c for c in train_final.columns if c.startswith('tfidf_')]

vt = VarianceThreshold(threshold=0.001)
tfidf_train_filtered = vt.fit_transform(train_final[tfidf_feature_cols])
tfidf_test_filtered  = vt.transform(test_final[tfidf_feature_cols])

kept_tfidf = [tfidf_feature_cols[i] for i in vt.get_support(indices=True)]
print(f"Variance threshold: dropped {len(tfidf_feature_cols)-len(kept_tfidf)} TF-IDF columns")
print(f"Remaining TF-IDF columns: {len(kept_tfidf)}")

# Rebuild with filtered TF-IDF
train_final = train_final.drop(columns=tfidf_feature_cols)
test_final  = test_final.drop(columns=tfidf_feature_cols)

train_final = pd.concat([
    pd.DataFrame(tfidf_train_filtered, columns=kept_tfidf),
    train_final.reset_index(drop=True)
], axis=1)

test_final = pd.concat([
    pd.DataFrame(tfidf_test_filtered, columns=kept_tfidf),
    test_final.reset_index(drop=True)
], axis=1)

print(f"\nFinal Train : {train_final.shape}")
print(f"Final Test  : {test_final.shape}")
print(f"Total features: {train_final.shape[1] - 1}")

# 9. SAVE
os.makedirs('outputs', exist_ok=True)

train_final.to_csv('outputs/train_features.csv', index=False)
test_final.to_csv('outputs/test_features.csv',   index=False)

with open('outputs/tfidf_model.pkl', 'wb') as f:
    pickle.dump(tfidf, f)

with open('outputs/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('outputs/variance_threshold.pkl', 'wb') as f:
    pickle.dump(vt, f)

print(f"\n✅ Saved:")
print(f"   outputs/train_features.csv")
print(f"   outputs/test_features.csv")
print(f"   outputs/tfidf_model.pkl")
print(f"   outputs/scaler.pkl")
print(f"   outputs/variance_threshold.pkl")