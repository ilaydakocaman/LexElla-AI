# ⚖️ LexElla AI — Legal Decision Prediction System

A machine learning system that predicts Turkish Court of Cassation 
(Yargıtay) decision outcomes using NLP and ML.

## 🎯 Project Overview

Automatically classifies court decisions as **ACCEPT** or **REJECT** 
based on legal text analysis.

- **Dataset:** 150 manually curated Yargıtay decisions
- **Models:** Logistic Regression + Random Forest
- **NLP:** TF-IDF Vectorization (50 features)
- **Best Model:** Random Forest — 83.3% accuracy, Gap: 0.037

## 🚀 How to Run

### Install dependencies
pip install pandas numpy scikit-learn openpyxl plotly streamlit

### Run pipeline
python 0_dataset_pipeline.py
python 1_feature_engineering.py
python 2_model.py
python 3_evaluate.py

### Launch interface
streamlit run 4_app.py

## 📁 Project Structure

LexElla_AI/
├── data/
│   └── criminal_law_FINALL.xlsx
├── outputs/
├── 0_dataset_pipeline.py
├── 1_feature_engineering.py
├── 2_model.py
├── 3_evaluate.py
├── 4_app.py
└── requirements.txt

## 🔍 Key Features

- **Data Leakage Prevention:** Outcome keywords manually removed
- **Overfitting Control:** 4-layer prevention strategy
- **Feature Selection:** 65 → 15 features via RF+LR intersection
- **Gap Analysis:** Train F1 - CV F1 monitoring
- **Web Interface:** Streamlit dashboard with live predictions

## 👥 Team

- İlayda Kocaman
- Zeynep Nazlı Coşkun  
- Buse Uygul

## ⚠️ Disclaimer

For academic research purposes only.