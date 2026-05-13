"""
LexElla AI — Legal Decision Prediction System
Usage:
    streamlit run 4_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from datetime import datetime

st.set_page_config(
    page_title="LexElla AI",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=Inter:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.lex-header {
    background: linear-gradient(135deg, #FDF6EE 0%, #FAF0E6 40%, #F5E6D3 100%);
    border: 1px solid #D4A96A;
    border-radius: 24px;
    padding: 32px 40px;
    margin-bottom: 28px;
    display: flex;
    align-items: center;
    gap: 24px;
    box-shadow: 0 4px 20px rgba(212,169,106,0.12);
}
.lex-logo {
    font-family: 'Playfair Display', serif;
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, #A85568, #C4956A);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: 3px;
    line-height: 1;
}
.lex-tagline {
    font-size: 0.7rem;
    color: #B8946A;
    letter-spacing: 4px;
    text-transform: uppercase;
    margin-top: 6px;
}
.lex-badge {
    background: linear-gradient(135deg, #A85568, #C4956A);
    color: white;
    font-size: 0.62rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    padding: 6px 16px;
    border-radius: 20px;
    margin-left: auto;
    box-shadow: 0 2px 8px rgba(168,85,104,0.3);
}
.sec-label {
    font-size: 0.62rem;
    font-weight: 600;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #C4956A;
    margin-bottom: 10px;
    margin-top: 6px;
}
.stat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 8px; }
.stat-card {
    background: linear-gradient(135deg, #FFFBF7, #FDF5EE);
    border: 1px solid #E8D5BA;
    border-radius: 14px;
    padding: 14px 8px;
    text-align: center;
    box-shadow: 0 2px 8px rgba(196,149,106,0.08);
    transition: transform 0.2s;
}
.stat-card:hover { transform: translateY(-2px); }
.stat-num {
    font-family: 'Playfair Display', serif;
    font-size: 1.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, #A85568, #C4956A);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
}
.stat-lbl { font-size: 0.58rem; letter-spacing: 1.5px; text-transform: uppercase; color: #C4956A; margin-top: 3px; }
.stat-desc { font-size: 0.62rem; color: #B8946A; margin-top: 4px; font-style: italic; }
.info-box {
    background: linear-gradient(135deg, #FFFBF7, #FDF5EE);
    border-left: 3px solid #C4956A;
    border-radius: 0 10px 10px 0;
    padding: 10px 12px;
    margin: 6px 0;
    font-size: 0.72rem;
    color: #6B4A3A;
    line-height: 1.5;
}
.info-box-title {
    font-size: 0.62rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #A85568;
    margin-bottom: 4px;
}
.result-box {
    border-radius: 24px;
    padding: 40px 28px;
    text-align: center;
    margin-bottom: 20px;
    animation: fadeInUp 0.6s ease;
    box-shadow: 0 8px 32px rgba(0,0,0,0.08);
}
.result-box-accept { background: linear-gradient(135deg, #F0FBF1 0%, #D6F0D8 100%); border: 2px solid #7BC47E; }
.result-box-reject { background: linear-gradient(135deg, #FFF5F5 0%, #FFD6D9 100%); border: 2px solid #E07878; }
.result-verdict-label { font-size: 0.62rem; letter-spacing: 5px; text-transform: uppercase; color: #999; margin-bottom: 8px; }
.result-verdict-text { font-family: 'Playfair Display', serif; font-size: 3.2rem; font-weight: 700; letter-spacing: 8px; line-height: 1; }
.result-conf { font-size: 1.4rem; font-weight: 600; margin-top: 10px; }
.result-verdict-sub { font-size: 0.78rem; color: #777; margin-top: 8px; letter-spacing: 1px; }

@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}

.chip { display: inline-block; border-radius: 20px; padding: 5px 14px; font-size: 0.72rem; font-weight: 500; margin: 3px; letter-spacing: 0.5px; transition: transform 0.2s; }
.chip:hover { transform: translateY(-2px); }
.chip-a { background:#EDF7EE; border:1.5px solid #7BC47E; color:#2E7D32; }
.chip-r { background:#FFF0F1; border:1.5px solid #E07878; color:#C62828; }
.chip-n { background:#FAF5EE; border:1.5px solid #E8D5BA; color:#C4956A; text-decoration:line-through; opacity:0.6; }

.mc-card { border-radius: 16px; padding: 20px 14px; text-align: center; box-shadow: 0 4px 16px rgba(0,0,0,0.06); transition: transform 0.2s; }
.mc-card:hover { transform: translateY(-3px); }
.mc-card-a { background: linear-gradient(135deg,#EDF7EE,#D6F0D8); border:1.5px solid #7BC47E; }
.mc-card-r { background: linear-gradient(135deg,#FFF0F1,#FFD6D9); border:1.5px solid #E07878; }
.mc-title { font-size:0.6rem; letter-spacing:2px; text-transform:uppercase; color:#888; margin-bottom:8px; }
.mc-verdict { font-family:'Playfair Display',serif; font-size:1.5rem; font-weight:700; letter-spacing:3px; }
.mc-prob { font-size:0.8rem; color:#666; margin-top:6px; }

.history-row {
    background: linear-gradient(135deg, #FFFBF7, #FDF5EE);
    border: 1px solid #E8D5BA;
    border-radius: 12px;
    padding: 10px 16px;
    margin-bottom: 6px;
    font-size: 0.76rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.hist-accept { color: #2E7D32; font-weight: 600; }
.hist-reject { color: #C62828; font-weight: 600; }
.gold-divider { border: none; border-top: 1px solid #E8D5BA; margin: 16px 0; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FDF6EE 0%, #FAF0E6 50%, #F5E6D3 100%) !important;
    border-right: 1px solid #E8D5BA !important;
}
textarea {
    border-radius: 16px !important;
    border-color: #E8D5BA !important;
    background: #FFFBF7 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.88rem !important;
}
.stButton > button {
    border-radius: 12px !important;
    font-weight: 500 !important;
    letter-spacing: 1px !important;
    transition: all 0.2s !important;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    with open('outputs/tfidf_model.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    with open('outputs/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('outputs/variance_threshold.pkl', 'rb') as f:
        vt = pickle.load(f)
    with open('outputs/lr_model_selected.pkl', 'rb') as f:
        lr = pickle.load(f)
    with open('outputs/rf_model_selected.pkl', 'rb') as f:
        rf = pickle.load(f)
    with open('outputs/selected_features.pkl', 'rb') as f:
        selected = pickle.load(f)
    return tfidf, scaler, vt, lr, rf, selected

tfidf, scaler, vt, lr_model, rf_model, selected_features = load_models()

if "history" not in st.session_state:
    st.session_state.history = []

SAMPLE = """MAHKEMESİ: Ağır Ceza Mahkemesi SAYISI: 2021/341 E., 2022/89 K.
SUÇ: Kasten yaralama
Bölge adliye mahkemesince verilen hükümler temyiz edilmekle dosya incelenerek
gereği düşünüldü. Sanık hakkında kasten yaralama suçundan TCK'nın 86. maddesi
uyarınca mahkumiyet kararı verilmiş olup bilirkişi raporu doğrultusunda
değerlendirme yapılmıştır. Yapılan yargılamaya ve dosya içeriğine göre
sanık hakkında kurulan hükümde ileri sürülen temyiz sebepleri yönünden
bir isabetsizlik bulunmadığı anlaşılmakla sanıklar müdafilerinin temyiz
istemleri yerinde görülmemiştir."""

# Numeric columns — same as feature_engineering.py
NUMERIC_COLS = [
    'LENGTH', 'INSUFFICIENT_EXAMINATION', 'EXPERT_WITNESS',
    'STATUTE_REFERENCE_COUNT', 'APPEAL_COUNT', 'REVERSAL',
    'PROCEDURAL_VIOLATION', 'PRECEDENT_CITED', 'EVIDENCE_COUNT'
]

ALL_CASE_TYPES = [
    "Criminal Law", "Compensation & Damages", "Procedural Law",
    "Real Estate & Land", "Execution & Bankruptcy", "Social Security & Labor"
]

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:20px 0 12px 0;">
        <div style="font-family:'Playfair Display',serif; font-size:2rem;
                    font-weight:700; background:linear-gradient(135deg,#A85568,#C4956A);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                    letter-spacing:3px;">⚖️ LexElla</div>
        <div style="font-size:0.6rem; color:#C4956A; letter-spacing:3px;
                    text-transform:uppercase; margin-top:4px;">AI Legal Analysis</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)

    # Model selection
    st.markdown('<p class="sec-label">🤖 Model Selection</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
        <div class="info-box-title">What is this?</div>
        Choose the ML algorithm. Random Forest uses 300 decision trees.
        Logistic Regression uses a linear boundary. Both trained on
        15 selected features for optimal generalization.
    </div>
    """, unsafe_allow_html=True)
    model_choice   = st.radio("", ["Logistic Regression", "Random Forest"],
                              index=1, label_visibility="collapsed")
    selected_model = lr_model if model_choice == "Logistic Regression" else rf_model
    st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)

    # Dataset overview
    st.markdown('<p class="sec-label">📊 Dataset Overview</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
        <div class="info-box-title">Data Source</div>
        Manually curated and cleaned Court of Cassation decisions.
        Outcome keywords removed to prevent data leakage.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <div class="stat-grid">
        <div class="stat-card">
            <div class="stat-num">150</div>
            <div class="stat-lbl">Cases</div>
            <div class="stat-desc">cleaned decisions</div>
        </div>
        <div class="stat-card">
            <div class="stat-num">15</div>
            <div class="stat-lbl">Features</div>
            <div class="stat-desc">after selection</div>
        </div>
        <div class="stat-card">
            <div class="stat-num">120</div>
            <div class="stat-lbl">Train</div>
            <div class="stat-desc">80% split</div>
        </div>
        <div class="stat-card">
            <div class="stat-num">30</div>
            <div class="stat-lbl">Test</div>
            <div class="stat-desc">20% split</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)
    st.caption("v2.0 · LexElla AI · Legal ML Research · 2025")

# Auto-detect structured inputs from text (used at prediction time)
def auto_detect_flags(text: str):
    tl = text.lower()
    return dict(
        case_type      = "Criminal Law",
        appeal_count   = 1,
        statute_ref    = 2,
        evidence_count = 0,
        expert         = "bilirkişi" in tl,
        insuff         = any(k in tl for k in ["eksik inceleme", "eksik araştırma"]),
        reversal       = any(k in tl for k in ["bozulmasına", "bozma"]),
        proc_viol      = any(k in tl for k in ["usule aykırı", "hukuka aykırı"]),
        precedent      = any(k in tl for k in ["içtihat", "emsal"]),
    )

def build_input(text, case_type, appeal_count, statute_ref,
                evidence_count, expert, insuff, reversal,
                proc_viol, precedent):
    """
    Replicates 1_feature_engineering.py pipeline exactly:
    TF-IDF → numeric → OHE → scale numeric → variance threshold → select features
    """
    # TF-IDF
    tfidf_vec  = tfidf.transform([text])
    tfidf_cols = [f'tfidf_{w}' for w in tfidf.get_feature_names_out()]
    tfidf_df   = pd.DataFrame(tfidf_vec.toarray(), columns=tfidf_cols)

    # Numeric
    numeric_df = pd.DataFrame([{
        'LENGTH'                  : len(text),
        'INSUFFICIENT_EXAMINATION': int(insuff),
        'EXPERT_WITNESS'          : int(expert),
        'STATUTE_REFERENCE_COUNT' : statute_ref,
        'APPEAL_COUNT'            : appeal_count,
        'REVERSAL'                : int(reversal),
        'PROCEDURAL_VIOLATION'    : int(proc_viol),
        'PRECEDENT_CITED'         : int(precedent),
        'EVIDENCE_COUNT'          : evidence_count,
    }])

    # OHE — CASE_TYPE only
    ohe = {f'CASE_TYPE_{ct}': [1 if case_type == ct else 0]
           for ct in ALL_CASE_TYPES}
    ohe_df = pd.DataFrame(ohe)

    # Combine
    X = pd.concat([tfidf_df, numeric_df, ohe_df], axis=1)

    # Scale numeric (same scaler fitted on train)
    X[NUMERIC_COLS] = scaler.transform(X[NUMERIC_COLS])

    # Variance threshold (same vt fitted on train TF-IDF)
    tfidf_feature_cols = [c for c in X.columns if c.startswith('tfidf_')]
    kept_tfidf = [tfidf_feature_cols[i] for i in vt.get_support(indices=True)]
    tfidf_filtered = vt.transform(X[tfidf_feature_cols])
    X = X.drop(columns=tfidf_feature_cols)
    X = pd.concat([
        pd.DataFrame(tfidf_filtered, columns=kept_tfidf),
        X.reset_index(drop=True)
    ], axis=1)

    # Select features
    for col in selected_features:
        if col not in X.columns:
            X[col] = 0
    X = X[selected_features]

    return X

st.markdown("""
<div class="lex-header">
    <div>
        <div class="lex-logo">⚖️ LexElla AI</div>
        <div class="lex-tagline">Court of Cassation · Decision Intelligence System</div>
    </div>
    <div class="lex-badge">✦ AI Powered</div>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.15, 1], gap="large")

with left:
    st.markdown('<p class="sec-label">📄 Case Decision Text</p>', unsafe_allow_html=True)
    text = st.text_area("", height=260,
        placeholder="Paste the Court of Cassation decision text here...",
        key="text_input", label_visibility="collapsed")

    b1, b2, b3 = st.columns([3, 1.2, 1])
    with b1: predict_btn = st.button("⚖️  Predict Decision",
                                     use_container_width=True, type="primary")
    with b2: sample_btn  = st.button("📄 Sample", use_container_width=True)
    with b3: clear_btn   = st.button("✕ Clear",  use_container_width=True)

    if sample_btn:
        st.session_state["text_input"] = SAMPLE
        st.rerun()
    if clear_btn:
        st.session_state["text_input"] = ""
        st.rerun()

    if text.strip():
        wc = len(text.split())
        cc = len(text)
        st.markdown(f"""
        <div style="display:flex; gap:16px; margin-top:8px;">
            <span style="font-size:0.72rem; color:#C4956A;">📝 {wc} words</span>
            <span style="font-size:0.72rem; color:#C4956A;">🔤 {cc} characters</span>
        </div>""", unsafe_allow_html=True)

    # Session history
    if st.session_state.history:
        st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)
        st.markdown('<p class="sec-label">🕐 Session History</p>', unsafe_allow_html=True)

        total   = len(st.session_state.history)
        accepts = sum(1 for h in st.session_state.history if h["verdict"] == "ACCEPT")
        rejects = total - accepts

        hc1, hc2, hc3 = st.columns(3)
        hc1.metric("Total", total)
        hc2.metric("✅ Accept", accepts)
        hc3.metric("❌ Reject", rejects)

        for i, h in enumerate(reversed(st.session_state.history[-5:])):
            vcls = "hist-accept" if h["verdict"] == "ACCEPT" else "hist-reject"
            st.markdown(f"""
            <div class="history-row">
                <span style="color:#B8946A">#{total-i} · {h['time']} · {h['model']}</span>
                <span class="{vcls}">{h['verdict']} ({h['conf']:.0f}%)</span>
            </div>""", unsafe_allow_html=True)

        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()

with right:
    if predict_btn and text.strip():
        with st.spinner("Analyzing case..."):
            flags = auto_detect_flags(text)
            X = build_input(
                text,
                flags["case_type"], flags["appeal_count"], flags["statute_ref"],
                flags["evidence_count"], flags["expert"], flags["insuff"],
                flags["reversal"], flags["proc_viol"], flags["precedent"]
            )

            pred    = selected_model.predict(X)[0]
            prob    = selected_model.predict_proba(X)[0]
            lr_pred = lr_model.predict(X)[0]
            lr_prob = lr_model.predict_proba(X)[0]
            rf_pred = rf_model.predict(X)[0]
            rf_prob = rf_model.predict_proba(X)[0]

            st.session_state.history.append({
                "time"   : datetime.now().strftime("%H:%M"),
                "verdict": "ACCEPT" if pred == 1 else "REJECT",
                "conf"   : prob[1]*100 if pred == 1 else prob[0]*100,
                "model"  : "RF" if model_choice == "Random Forest" else "LR",
            })

        # Result box
        if pred == 1:
            st.markdown(f"""
            <div class="result-box result-box-accept">
                <div class="result-verdict-label">Verdict</div>
                <div class="result-verdict-text" style="color:#2E7D32">ACCEPT</div>
                <div class="result-conf" style="color:#388E3C">{prob[1]*100:.1f}% confidence</div>
                <div class="result-verdict-sub">Appeal application likely to be accepted</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-box result-box-reject">
                <div class="result-verdict-label">Verdict</div>
                <div class="result-verdict-text" style="color:#C62828">REJECT</div>
                <div class="result-conf" style="color:#D32F2F">{prob[0]*100:.1f}% confidence</div>
                <div class="result-verdict-sub">Appeal application likely to be rejected</div>
            </div>""", unsafe_allow_html=True)

        # Gauge + Radar
        g1, g2 = st.columns(2)
        with g1:
            gauge_val   = prob[1] * 100
            gauge_color = "#2E7D32" if pred == 1 else "#C62828"
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=gauge_val,
                number={"suffix":"%","font":{"size":24,"color":gauge_color}},
                gauge={
                    "axis"       : {"range":[0,100],"tickwidth":1,"tickcolor":"#E8D5BA"},
                    "bar"        : {"color":gauge_color,"thickness":0.28},
                    "bgcolor"    : "rgba(0,0,0,0)",
                    "borderwidth": 0,
                    "steps"      : [{"range":[0,50],"color":"rgba(255,240,241,0.5)"},
                                    {"range":[50,100],"color":"rgba(240,251,241,0.5)"}],
                    "threshold"  : {"line":{"color":gauge_color,"width":3},
                                    "thickness":0.75,"value":gauge_val}
                },
                title={"text":"ACCEPT Prob.","font":{"size":10,"color":"#C4956A"}}
            ))
            fig_gauge.update_layout(height=180, margin=dict(t=36,b=0,l=10,r=10),
                                    paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_gauge, use_container_width=True)

        with g2:
            tl = text.lower()
            radar_labels = ["Expert","Precedent","No Reversal","No Violation","No Intent","Insuff.Exam"]
            radar_vals   = [
                1 if "bilirkişi" in tl else 0,
                1 if any(k in tl for k in ["içtihat","emsal"]) else 0,
                0 if any(k in tl for k in ["bozulmasına","bozma"]) else 1,
                0 if any(k in tl for k in ["usule aykırı","hukuka aykırı"]) else 1,
                0 if any(k in tl for k in ["kasten","kast"]) else 1,
                1 if any(k in tl for k in ["eksik inceleme","eksik araştırma"]) else 0,
            ]
            fig_radar = go.Figure(go.Scatterpolar(
                r=radar_vals + [radar_vals[0]],
                theta=radar_labels + [radar_labels[0]],
                fill='toself',
                fillcolor='rgba(168,85,104,0.15)',
                line=dict(color='#A85568', width=2),
                marker=dict(color='#A85568', size=6)
            ))
            fig_radar.update_layout(
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(visible=True, range=[0,1],
                                   tickfont=dict(size=8), gridcolor="#E8D5BA"),
                    angularaxis=dict(tickfont=dict(size=8,color="#8B6A4A"),
                                     gridcolor="#E8D5BA")
                ),
                showlegend=False, height=180,
                margin=dict(t=20,b=20,l=30,r=30),
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        # Confidence bars
        accept_pct = int(prob[1] * 100)
        reject_pct = int(prob[0] * 100)
        st.markdown(f"""
        <div style="margin:8px 0;">
            <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                <span style="font-size:0.72rem; font-weight:600; color:#2E7D32;">✅ ACCEPT</span>
                <span style="font-size:0.72rem; font-weight:600; color:#2E7D32;">{accept_pct}%</span>
            </div>
            <div style="background:#F0F0F0; border-radius:10px; height:10px; overflow:hidden;">
                <div style="width:{accept_pct}%; height:100%;
                            background:linear-gradient(90deg,#7BC47E,#2E7D32);
                            border-radius:10px; box-shadow:0 2px 6px rgba(46,125,50,0.3);">
                </div>
            </div>
        </div>
        <div style="margin:8px 0;">
            <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                <span style="font-size:0.72rem; font-weight:600; color:#C62828;">❌ REJECT</span>
                <span style="font-size:0.72rem; font-weight:600; color:#C62828;">{reject_pct}%</span>
            </div>
            <div style="background:#F0F0F0; border-radius:10px; height:10px; overflow:hidden;">
                <div style="width:{reject_pct}%; height:100%;
                            background:linear-gradient(90deg,#E07878,#C62828);
                            border-radius:10px; box-shadow:0 2px 6px rgba(198,40,40,0.3);">
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)

        # Model comparison
        st.markdown('<p class="sec-label">🤖 Model Comparison</p>', unsafe_allow_html=True)
        mc1, mc2 = st.columns(2)
        for col, m_pred, m_prob, m_name in [
            (mc1, lr_pred, lr_prob, "LOGISTIC REG."),
            (mc2, rf_pred, rf_prob, "RANDOM FOREST")
        ]:
            v  = "ACCEPT" if m_pred == 1 else "REJECT"
            cl = "mc-card-a" if m_pred == 1 else "mc-card-r"
            vc = "#2E7D32" if m_pred == 1 else "#C62828"
            with col:
                st.markdown(f"""
                <div class="mc-card {cl}">
                    <div class="mc-title">{m_name}</div>
                    <div class="mc-verdict" style="color:{vc}">{v}</div>
                    <div class="mc-prob">{m_prob[1]*100:.1f}% accept</div>
                </div>""", unsafe_allow_html=True)

        st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)

        # Feature signals bar
        st.markdown('<p class="sec-label">📊 Top Feature Signals</p>', unsafe_allow_html=True)
        tl = text.lower()
        feat_data = {
            "Expert Witness"  : 1 if "bilirkişi" in tl else 0,
            "Precedent"       : 1 if any(k in tl for k in ["içtihat","emsal"]) else 0,
            "Insuff. Exam"    : 1 if any(k in tl for k in ["eksik inceleme","eksik araştırma"]) else 0,
            "Reversal"        : 1 if any(k in tl for k in ["bozulmasına","bozma"]) else 0,
            "Proc. Violation" : 1 if any(k in tl for k in ["usule aykırı","hukuka aykırı"]) else 0,
            "Intent"          : 1 if any(k in tl for k in ["kasten","kast"]) else 0,
        }
        feat_df = pd.DataFrame({
            "Feature"  : list(feat_data.keys()),
            "Detected" : list(feat_data.values()),
            "Direction": ["accept","accept","reject","reject","reject","reject"]
        })
        colors = ["#7BC47E" if d=="accept" else "#E07878" for d in feat_df["Direction"]]
        fig_bar = go.Figure(go.Bar(
            x=feat_df["Detected"], y=feat_df["Feature"],
            orientation='h', marker_color=colors, marker_line_width=0,
            text=["✓ detected" if v==1 else "– not found" for v in feat_df["Detected"]],
            textposition="outside",
            textfont=dict(size=9, color="#8B6A4A")
        ))
        fig_bar.update_layout(
            height=200, margin=dict(t=10,b=10,l=10,r=80),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(range=[0,1.4], showticklabels=False,
                       showgrid=False, zeroline=False),
            yaxis=dict(tickfont=dict(size=9, color="#8B6A4A"),
                       gridcolor="#F0E8DA"),
            bargap=0.3
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # Detected chips
        st.markdown('<p class="sec-label">🏷️ Detected Features</p>', unsafe_allow_html=True)
        feats = {
            "Expert Witness"  : ("a", feat_data["Expert Witness"]==1),
            "Precedent"       : ("a", feat_data["Precedent"]==1),
            "Insuff. Exam"    : ("r", feat_data["Insuff. Exam"]==1),
            "Reversal Signal" : ("r", feat_data["Reversal"]==1),
            "Proc. Violation" : ("r", feat_data["Proc. Violation"]==1),
            "Intent"          : ("r", feat_data["Intent"]==1),
        }
        chips = '<div style="line-height:2.6">'
        for label, (direction, detected) in feats.items():
            if detected:
                arrow = "▲" if direction == "a" else "▼"
                cls   = "chip-a" if direction == "a" else "chip-r"
            else:
                arrow = "–"
                cls   = "chip-n"
            chips += f'<span class="chip {cls}">{arrow} {label}</span>'
        chips += '</div>'
        st.markdown(chips, unsafe_allow_html=True)

        st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)

        # Export
        st.markdown('<p class="sec-label">📥 Export Report</p>', unsafe_allow_html=True)
        report_text = f"""LEXELLA AI — CASE ANALYSIS REPORT
{'='*50}
Date         : {datetime.now().strftime("%Y-%m-%d %H:%M")}
Model        : {model_choice}
Case Type    : {flags["case_type"]}
{'='*50}
VERDICT      : {'ACCEPT' if pred == 1 else 'REJECT'}
Confidence   : {prob[1]*100:.1f}% ACCEPT / {prob[0]*100:.1f}% REJECT
{'='*50}
MODEL COMPARISON
Logistic Reg : {'ACCEPT' if lr_pred==1 else 'REJECT'} ({lr_prob[1]*100:.1f}%)
Random Forest: {'ACCEPT' if rf_pred==1 else 'REJECT'} ({rf_prob[1]*100:.1f}%)
{'='*50}
DETECTED FEATURES
"""
        for label, (direction, detected) in feats.items():
            status = "DETECTED" if detected else "NOT DETECTED"
            report_text += f"{label:<25}: {status}\n"
        report_text += f"{'='*50}\nCASE TEXT (excerpt)\n{text[:400]}...\n{'='*50}\n"
        report_text += "⚠️ Academic research purposes only.\nLexElla AI v2.0\n"

        ec1, ec2 = st.columns(2)
        with ec1:
            st.download_button("📄 Download .txt",
                data=report_text.encode("utf-8"),
                file_name=f"lexella_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                mime="text/plain", use_container_width=True)
        with ec2:
            report_df = pd.DataFrame([{
                "Date"      : datetime.now().strftime("%Y-%m-%d %H:%M"),
                "Model"     : model_choice,
                "Case Type" : flags["case_type"],
                "Verdict"   : "ACCEPT" if pred==1 else "REJECT",
                "Confidence": f"{prob[1]*100:.1f}%",
                "LR"        : "ACCEPT" if lr_pred==1 else "REJECT",
                "RF"        : "ACCEPT" if rf_pred==1 else "REJECT",
            }])
            st.download_button("📊 Download .csv",
                data=report_df.to_csv(index=False).encode("utf-8"),
                file_name=f"lexella_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv", use_container_width=True)

    elif predict_btn and not text.strip():
        st.warning("⚠️ Please enter the case decision text.")
    else:
        st.markdown("""
        <div style="text-align:center; padding:80px 20px; color:#D4B896;">
            <div style="font-size:4.5rem; margin-bottom:20px;
                        filter:drop-shadow(0 4px 12px rgba(196,149,106,0.3));">⚖️</div>
            <div style="font-family:'Playfair Display',serif; font-size:1rem;
                        color:#C4956A; letter-spacing:3px; margin-bottom:8px;">
                LexElla AI
            </div>
            <div style="font-size:0.72rem; letter-spacing:3px; text-transform:uppercase;">
                Enter case text and predict
            </div>
        </div>
        """, unsafe_allow_html=True)