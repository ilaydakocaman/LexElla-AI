import pandas as pd
from sklearn.model_selection import train_test_split

# 1. LOAD DATA
df = pd.read_excel('data/criminal_law_FINALL.xlsx')
print(f"Raw data: {df.shape[0]} rows, {df.shape[1]} columns")

# 2. QUALITY CHECK
print(f"\n--- Quality Check ---")
print(f"Total rows       : {len(df)}")
print(f"Missing values   : {df.isnull().sum().sum()}")
print(f"\nLABEL distribution:")
print(f"  ACCEPT : {(df['LABEL']=='ACCEPT').sum()}")
print(f"  REJECT : {(df['LABEL']=='REJECT').sum()}")

binary_cols = [
    'UNANIMOUS', 'INSUFFICIENT_EXAMINATION', 'EXPERT_WITNESS',
    'REVERSAL', 'PROCEDURAL_VIOLATION', 'PRECEDENT_CITED',
    'SENTENCE_REDUCTION', 'INTENT', 'EVIDENCE_REJECTED'
]
print(f"\nFeature distribution:")
for col in binary_cols:
    n   = df[col].sum()
    pct = n / len(df) * 100
    print(f"  {col:<30} : {n:3} cases ({pct:.1f}%)")

# 3. ALL ROWS RELIABLE — manually cleaned dataset
df_clean = df[df['RELIABLE'] == 1].drop(columns=['RELIABLE'])
df_clean = df_clean.reset_index(drop=True)
print(f"\nAfter RELIABLE filter: {df_clean.shape[0]} rows remaining")

# 4. TRAIN / TEST SPLIT
train_df, test_df = train_test_split(
    df_clean,
    test_size=0.2,
    stratify=df_clean['LABEL'],
    random_state=42
)

print(f"\n--- Train/Test Split ---")
print(f"Train : {len(train_df):3} rows | ACCEPT: {(train_df['LABEL']=='ACCEPT').sum()} | REJECT: {(train_df['LABEL']=='REJECT').sum()}")
print(f"Test  : {len(test_df):3} rows  | ACCEPT: {(test_df['LABEL']=='ACCEPT').sum()} | REJECT: {(test_df['LABEL']=='REJECT').sum()}")

# 5. SAVE
train_df.to_csv('data/train.csv', index=False)
test_df.to_csv('data/test.csv',   index=False)

print(f"\n✅ Saved:")
print(f"   data/train.csv  ({len(train_df)} rows)")
print(f"   data/test.csv   ({len(test_df)} rows)")