import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
import os
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                              accuracy_score, f1_score, roc_auc_score,
                              classification_report, roc_curve, auc)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from streamlit_javascript import st_javascript

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title='Emotion Detection via Typing',
    page_icon='🧠',
    layout='wide',
    initial_sidebar_state='expanded'
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
  .metric-card {
    background: #1e293b; border-radius: 12px; padding: 18px 20px;
    border: 1px solid rgba(99,102,241,0.3); text-align: center;
  }
  .metric-val { font-size: 2rem; font-weight: 700; color: #818cf8; }
  .metric-label { font-size: 0.78rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }
  .emotion-badge {
    display: inline-block; padding: 6px 18px; border-radius: 20px;
    font-weight: 700; font-size: 1rem; margin: 4px;
  }
  .section-title {
    font-size: 1.1rem; font-weight: 700; color: #e2e8f0;
    border-left: 4px solid #6366f1; padding-left: 12px; margin-bottom: 16px;
  }
  div[data-testid="stSidebar"] { background: #0f172a; }
  .stProgress > div > div { background: #6366f1; }
</style>
""", unsafe_allow_html=True)

# ── Constants ────────────────────────────────────────────────
EMOTION_COLORS = {
    'Neutral' : '#6366f1',
    'Happy'   : '#f59e0b',
    'Calm'    : '#10b981',
    'Angry'   : '#ef4444',
    'Stressed': '#8b5cf6'
}
EMOTION_EMOJI = {
    'Neutral':'😐', 'Happy':'😊', 'Calm':'😌',
    'Angry':'😠',  'Stressed':'😰'
}
EMOTIONS = ['Neutral', 'Happy', 'Calm', 'Angry', 'Stressed']

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(BASE_DIR, 'data', 'feature_matrix.csv')
model_path = os.path.join(BASE_DIR, 'models', 'emotion_model.pkl')

# ── Load data & model ────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv(data_path)

@st.cache_resource
def load_model():
    with open(model_path, 'rb') as f:
        return pickle.load(f)

df     = load_data()
bundle = load_model()
model        = bundle['model']
scaler       = bundle['scaler']
le           = bundle['encoder']
feature_cols = bundle['features']

# ── Sidebar navigation ────────────────────────────────────────
st.sidebar.markdown("## 🧠 Emotion Detection")
st.sidebar.markdown("*Applied Data Science Project*")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", [
    "🏠 Overview",
    "📊 EDA — Distributions",
    "📈 EDA — Timing Features",
    "🔥 EDA — Correlations",
    "🔬 EDA — Clusters (PCA / t-SNE)",
    "🤖 Model Performance",
    "⭐ Feature Importance",
    "🎮 Live Demo"
])

st.sidebar.markdown("---")
st.sidebar.markdown("**Files needed:**")
st.sidebar.markdown("✅ `feature_matrix.csv`")
st.sidebar.markdown("✅ `emotion_model.pkl`")
st.sidebar.markdown("---")
st.sidebar.caption("Run: `streamlit run dashboard.py`")


# ════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("🧠 Understanding & Predicting User Emotions via Typing Patterns")
    st.markdown("#### Applied Data Science Project — Analytics Dashboard")
    st.markdown("---")

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, val, label in zip(
        [c1, c2, c3, c4, c5],
        [f"{len(df):,}", f"{df['userId'].nunique()}", f"{len(feature_cols)}", "5", "~76%"],
        ["Total Sessions", "Unique Users", "Features", "Emotion Classes", "Model Accuracy"]
    ):
        col.markdown(f"""
        <div class="metric-card">
          <div class="metric-val">{val}</div>
          <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns([1.1, 1])

    with col1:
        st.markdown('<div class="section-title">📌 Project Overview</div>', unsafe_allow_html=True)
        st.markdown("""
        This project analyzes **keystroke dynamics** — the precise timing of how people type —
        to predict their **emotional state** in real time.

        Emotional stress, anger, or happiness subtly changes how fast you type,
        how long you hold keys, and how often you make errors.
        These micro-patterns are captured and fed into a machine learning model.

        **Pipeline:**
        `Raw Keystrokes → Feature Extraction → SMOTE Balancing → Random Forest → Emotion Label`

        **Key timing features:**
        - **D1U1** — Dwell time (key hold duration in ms)
        - **U1D2** — Flight time (gap between keystrokes)
        - **D1D2** — Down-Down latency (typing rhythm)
        - **Error rate** — Backspace/delete frequency
        - **Typing speed** — Keystrokes per second
        """)

    with col2:
        st.markdown('<div class="section-title">📊 Class Distribution</div>', unsafe_allow_html=True)
        counts = df['emotion'].value_counts().reindex(EMOTIONS)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        fig.patch.set_facecolor('#0f172a')
        ax.set_facecolor('#1e293b')
        bars = ax.barh(EMOTIONS, counts.values,
                       color=[EMOTION_COLORS[e] for e in EMOTIONS],
                       edgecolor='none', height=0.6)
        for bar, v in zip(bars, counts.values):
            ax.text(v + 2, bar.get_y() + bar.get_height()/2,
                    str(v), va='center', color='white', fontweight='bold', fontsize=10)
        ax.set_xlabel('Sessions', color='#94a3b8')
        ax.tick_params(colors='#94a3b8')
        ax.spines[['top','right','bottom']].set_visible(False)
        ax.spines['left'].set_color('#334155')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">📁 Dataset Summary</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({
            'Dataset'    : ['Fixed Text','Free Text','Frequency','Participants'],
            'Rows'       : ['46,871','28,412','478','123'],
            'Description': ['Keystroke logs — prompted text','Keystroke logs — free typing',
                            'Error/delete counts per session','User demographics']
        }), use_container_width=True, hide_index=True)
    with col2:
        st.markdown('<div class="section-title">🎯 Emotion Codes</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({
            'Emotion' : EMOTIONS,
            'Code'    : ['N','H','C','A','S'],
            'Emoji'   : [EMOTION_EMOJI[e] for e in EMOTIONS],
            'Sessions': [240, 108, 86, 84, 94]
        }), use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════
# PAGE: EDA DISTRIBUTIONS
# ════════════════════════════════════════════════════════════
elif page == "📊 EDA — Distributions":
    st.title("📊 EDA — Emotion Distributions")
    tab1, tab2, tab3 = st.tabs(["Class Distribution", "By Source", "By Typist Type"])

    def dark_fig(figsize):
        fig, ax = plt.subplots(figsize=figsize)
        fig.patch.set_facecolor('#0f172a')
        ax.set_facecolor('#1e293b')
        ax.tick_params(colors='#94a3b8')
        for sp in ax.spines.values(): sp.set_color('#334155')
        return fig, ax

    with tab1:
        counts = df['emotion'].value_counts().reindex(EMOTIONS)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        fig.patch.set_facecolor('#0f172a')
        for ax in axes: ax.set_facecolor('#1e293b'); ax.tick_params(colors='#94a3b8')

        colors = [EMOTION_COLORS[e] for e in EMOTIONS]
        axes[0].bar(EMOTIONS, counts, color=colors, edgecolor='none', width=0.6)
        axes[0].set_title('Session Count per Emotion', fontweight='bold', color='white')
        axes[0].set_ylabel('Count', color='#94a3b8')
        for i, v in enumerate(counts):
            axes[0].text(i, v+2, str(v), ha='center', fontweight='bold', color='white', fontsize=10)
        for sp in axes[0].spines.values(): sp.set_color('#334155')

        wedges, texts, autotexts = axes[1].pie(
            counts, labels=EMOTIONS, colors=colors, autopct='%1.1f%%',
            startangle=140, wedgeprops=dict(edgecolor='#0f172a', linewidth=2))
        for t in texts: t.set_color('#94a3b8')
        for t in autotexts: t.set_color('white'); t.set_fontweight('bold')
        axes[1].set_title('Emotion Distribution (%)', fontweight='bold', color='white')

        plt.tight_layout(); st.pyplot(fig); plt.close()

    with tab2:
        ct = pd.crosstab(df['source'], df['emotion'])[EMOTIONS]
        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor('#0f172a'); ax.set_facecolor('#1e293b')
        ct.plot(kind='bar', ax=ax, color=colors, edgecolor='none', width=0.6)
        ax.set_title('Emotion by Source (Fixed vs Free Text)', fontweight='bold', color='white')
        ax.set_xlabel(''); ax.set_ylabel('Count', color='#94a3b8')
        ax.set_xticklabels(['Fixed Text','Free Text'], rotation=0, color='white')
        ax.tick_params(colors='#94a3b8')
        ax.legend(title='Emotion', bbox_to_anchor=(1,1), labelcolor='white',
                  facecolor='#1e293b', edgecolor='#334155', title_fontsize=9)
        for sp in ax.spines.values(): sp.set_color('#334155')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with tab3:
        typist_label = {0:'One Finger', 1:'Two Finger', 2:'Touch Typist'}
        df['typistType_label'] = df['typistType_enc'].map(typist_label)
        ct  = pd.crosstab(df['typistType_label'], df['emotion'])[EMOTIONS]
        ctp = ct.div(ct.sum(axis=1), axis=0) * 100
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.patch.set_facecolor('#0f172a')
        for ax in axes: ax.set_facecolor('#1e293b'); ax.tick_params(colors='#94a3b8')

        ct.plot(kind='bar', ax=axes[0], color=colors, edgecolor='none')
        axes[0].set_title('Count by Typist Type', fontweight='bold', color='white')
        axes[0].tick_params(axis='x', rotation=15)
        axes[0].set_ylabel('Count', color='#94a3b8')

        ctp.plot(kind='bar', stacked=True, ax=axes[1], color=colors, edgecolor='none')
        axes[1].set_title('Emotion % by Typist Type (Stacked)', fontweight='bold', color='white')
        axes[1].tick_params(axis='x', rotation=15)
        axes[1].set_ylabel('Percentage (%)', color='#94a3b8')
        axes[1].legend(title='Emotion', bbox_to_anchor=(1,1), labelcolor='white',
                       facecolor='#1e293b', edgecolor='#334155')
        for ax in axes:
            for sp in ax.spines.values(): sp.set_color('#334155')
        plt.tight_layout(); st.pyplot(fig); plt.close()


# ════════════════════════════════════════════════════════════
# PAGE: TIMING FEATURES
# ════════════════════════════════════════════════════════════
elif page == "📈 EDA — Timing Features":
    st.title("📈 EDA — Keystroke Timing Features by Emotion")

    st.markdown("""
    | Feature | Meaning |
    |---|---|
    | **D1U1** | Dwell time — how long a key is held (ms) |
    | **U1D2** | Flight time — gap between releasing one key and pressing next (ms) |
    | **D1D2** | Down-Down — time between two consecutive key presses (ms) |
    | **D1U3/D1D3** | Trigraph timing — across 3 consecutive keys |
    """)
    st.markdown("---")

    feat_select = st.selectbox("Select feature to explore in detail:", [
        'D1U1_mean','U1D2_mean','D1D2_mean','D1U2_mean','U1U2_mean',
        'D1U3_mean','D1D3_mean','error_rate','typing_speed_proxy','rhythm_variance'
    ])

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        fig.patch.set_facecolor('#0f172a'); ax.set_facecolor('#1e293b')
        data_list = [df[df['emotion']==e][feat_select].dropna() for e in EMOTIONS]
        bp = ax.boxplot(data_list, patch_artist=True,
                        medianprops=dict(color='white', linewidth=2),
                        whiskerprops=dict(color='#94a3b8'),
                        capprops=dict(color='#94a3b8'),
                        flierprops=dict(marker='o', markerfacecolor='#64748b', markersize=3))
        for patch, e in zip(bp['boxes'], EMOTIONS):
            patch.set_facecolor(EMOTION_COLORS[e]); patch.set_alpha(0.85)
        ax.set_xticklabels([e[:3] for e in EMOTIONS], color='#94a3b8')
        ax.set_title(f'Box Plot: {feat_select}', fontweight='bold', color='white')
        ax.set_ylabel('Value (ms)', color='#94a3b8')
        ax.tick_params(colors='#94a3b8')
        for sp in ax.spines.values(): sp.set_color('#334155')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        fig.patch.set_facecolor('#0f172a'); ax.set_facecolor('#1e293b')
        means = df.groupby('emotion')[feat_select].mean().reindex(EMOTIONS)
        sems  = df.groupby('emotion')[feat_select].sem().reindex(EMOTIONS)
        ax.bar(EMOTIONS, means, yerr=sems, color=[EMOTION_COLORS[e] for e in EMOTIONS],
               capsize=6, edgecolor='none', width=0.6, error_kw={'ecolor':'white','alpha':0.6})
        ax.set_title(f'Mean ± SEM: {feat_select}', fontweight='bold', color='white')
        ax.set_ylabel('Value (ms)', color='#94a3b8')
        ax.set_xticklabels(EMOTIONS, rotation=20, color='#94a3b8')
        ax.tick_params(colors='#94a3b8')
        for sp in ax.spines.values(): sp.set_color('#334155')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")
    st.markdown('<div class="section-title">All 7 Timing Features at Once</div>', unsafe_allow_html=True)
    key_feats = ['D1U1_mean','U1D2_mean','D1D2_mean','D1U2_mean','U1U2_mean','D1U3_mean','D1D3_mean']
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig.patch.set_facecolor('#0f172a')
    axes = axes.flatten()
    for i, feat in enumerate(key_feats):
        ax = axes[i]; ax.set_facecolor('#1e293b')
        data_list = [df[df['emotion']==e][feat].dropna() for e in EMOTIONS]
        bp = ax.boxplot(data_list, patch_artist=True,
                        medianprops=dict(color='white',linewidth=1.5),
                        whiskerprops=dict(color='#64748b'),
                        capprops=dict(color='#64748b'),
                        flierprops=dict(marker='o',markerfacecolor='#475569',markersize=2))
        for patch, e in zip(bp['boxes'], EMOTIONS):
            patch.set_facecolor(EMOTION_COLORS[e]); patch.set_alpha(0.85)
        ax.set_xticklabels([e[:3] for e in EMOTIONS], fontsize=8, color='#94a3b8')
        ax.set_title(feat, fontsize=10, fontweight='bold', color='white')
        ax.tick_params(colors='#94a3b8')
        for sp in ax.spines.values(): sp.set_color('#334155')
    axes[-1].set_visible(False)
    plt.suptitle('All Keystroke Timing Features by Emotion', fontsize=13,
                 fontweight='bold', color='white')
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")
    st.markdown('<div class="section-title">Behavioral Features (Error Rate · Speed · Rhythm)</div>', unsafe_allow_html=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.patch.set_facecolor('#0f172a')
    for ax, feat, title in zip(axes,
        ['error_rate','typing_speed_proxy','rhythm_variance'],
        ['Error Rate (deletes/keystroke)','Typing Speed (keys/sec)','Rhythm Variance (U1D2 std)']):
        ax.set_facecolor('#1e293b')
        means = df.groupby('emotion')[feat].mean().reindex(EMOTIONS)
        sems  = df.groupby('emotion')[feat].sem().reindex(EMOTIONS)
        ax.bar(EMOTIONS, means, yerr=sems, color=[EMOTION_COLORS[e] for e in EMOTIONS],
               capsize=5, edgecolor='none', width=0.6,
               error_kw={'ecolor':'white','alpha':0.5})
        ax.set_title(title, fontweight='bold', color='white', fontsize=10)
        ax.set_xticklabels(EMOTIONS, rotation=20, color='#94a3b8', fontsize=8)
        ax.tick_params(colors='#94a3b8')
        for sp in ax.spines.values(): sp.set_color('#334155')
    plt.suptitle('Behavioral Features by Emotion (Mean ± SEM)',
                 fontsize=12, fontweight='bold', color='white')
    plt.tight_layout(); st.pyplot(fig); plt.close()


# ════════════════════════════════════════════════════════════
# PAGE: CORRELATIONS
# ════════════════════════════════════════════════════════════
elif page == "🔥 EDA — Correlations":
    st.title("🔥 Feature Correlation Analysis")

    heatmap_cols = [c for c in feature_cols if '_mean' in c or c in
                    ['error_rate','typing_speed_proxy','rhythm_variance',
                     'delFreq_sum','TotTime_mean','keystroke_count']]
    corr = df[heatmap_cols].corr()

    fig, ax = plt.subplots(figsize=(14, 11))
    fig.patch.set_facecolor('#0f172a'); ax.set_facecolor('#1e293b')
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
                center=0, vmin=-1, vmax=1, linewidths=0.3,
                annot_kws={'size':7, 'color':'white'}, ax=ax,
                cbar_kws={'shrink':0.8})
    ax.set_title('Feature Correlation Heatmap', fontsize=14,
                 fontweight='bold', color='white', pad=14)
    ax.tick_params(colors='#94a3b8')
    plt.xticks(rotation=45, ha='right', fontsize=8, color='#94a3b8')
    plt.yticks(fontsize=8, color='#94a3b8')
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")
    st.markdown('<div class="section-title">Top Correlated Feature Pairs</div>', unsafe_allow_html=True)
    cp = corr.abs().unstack().sort_values(ascending=False)
    cp = cp[cp < 1.0].drop_duplicates().head(15).reset_index()
    cp.columns = ['Feature A','Feature B','Abs Correlation']
    cp['Abs Correlation'] = cp['Abs Correlation'].round(4)
    cp.insert(0, 'Rank', range(1, len(cp)+1))
    st.dataframe(cp, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════
# PAGE: CLUSTERS
# ════════════════════════════════════════════════════════════
elif page == "🔬 EDA — Clusters (PCA / t-SNE)":
    st.title("🔬 Dimensionality Reduction & Clustering")
    st.markdown("Reduces 47 features → 2D to visualize emotion cluster separation.")

    X_all = df[feature_cols].fillna(0)
    sc2   = StandardScaler()
    X_sc  = sc2.fit_transform(X_all)

    tab1, tab2 = st.tabs(["PCA", "t-SNE"])

    def scatter_plot(X_2d, title, xlabel, ylabel):
        fig, ax = plt.subplots(figsize=(8, 6))
        fig.patch.set_facecolor('#0f172a'); ax.set_facecolor('#1e293b')
        for emotion in EMOTIONS:
            mask = df['emotion'] == emotion
            ax.scatter(X_2d[mask,0], X_2d[mask,1], label=f"{EMOTION_EMOJI[emotion]} {emotion}",
                       color=EMOTION_COLORS[emotion], alpha=0.75, s=55,
                       edgecolors='none')
        ax.set_xlabel(xlabel, color='#94a3b8')
        ax.set_ylabel(ylabel, color='#94a3b8')
        ax.set_title(title, fontweight='bold', color='white')
        ax.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='white',
                  title='Emotion', title_fontsize=9)
        ax.tick_params(colors='#64748b')
        for sp in ax.spines.values(): sp.set_color('#334155')
        plt.tight_layout()
        return fig

    with tab1:
        pca = PCA(n_components=2, random_state=42)
        X_2d = pca.fit_transform(X_sc)
        var1 = pca.explained_variance_ratio_[0]*100
        var2 = pca.explained_variance_ratio_[1]*100
        fig = scatter_plot(X_2d, 'PCA — 2D Projection',
                           f'PC1 ({var1:.1f}% variance)', f'PC2 ({var2:.1f}% variance)')
        st.pyplot(fig); plt.close()
        total_var = (var1+var2)
        st.info(f"Total variance explained by 2 components: **{total_var:.1f}%**")

    with tab2:
        with st.spinner("Running t-SNE (may take ~15 seconds)..."):
            tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
            X_tsne = tsne.fit_transform(X_sc)
        fig = scatter_plot(X_tsne, 't-SNE — Non-Linear Projection',
                           't-SNE Dimension 1', 't-SNE Dimension 2')
        st.pyplot(fig); plt.close()
        st.info("t-SNE reveals local cluster structure better than PCA for non-linear relationships.")


# ════════════════════════════════════════════════════════════
# PAGE: MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance & Evaluation")

    X = df[feature_cols].fillna(0)
    y_enc = le.transform(df['emotion'])
    _, X_test, _, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)
    X_test_sc = scaler.transform(X_test)
    y_pred    = model.predict(X_test_sc)
    y_prob    = model.predict_proba(X_test_sc)

    acc     = accuracy_score(y_test, y_pred)
    f1      = f1_score(y_test, y_pred, average='weighted')
    roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')

    c1, c2, c3, c4 = st.columns(4)
    for col, val, label in zip(
        [c1,c2,c3,c4],
        [f"{acc:.3f}", f"{f1:.3f}", f"{roc_auc:.3f}", bundle['model_name']],
        ["Accuracy","F1 Score (Weighted)","ROC-AUC (OvR)","Model"]
    ):
        col.markdown(f"""
        <div class="metric-card">
          <div class="metric-val">{val}</div>
          <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["Confusion Matrix", "Classification Report", "ROC Curves"])

    with tab1:
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(7, 5.5))
        fig.patch.set_facecolor('#0f172a'); ax.set_facecolor('#1e293b')
        ConfusionMatrixDisplay(cm, display_labels=le.classes_).plot(
            ax=ax, cmap='Blues', colorbar=False)
        ax.set_title(f'{bundle["model_name"]} — Confusion Matrix',
                     fontweight='bold', color='white')
        ax.tick_params(colors='#94a3b8')
        ax.set_xticklabels(le.classes_, rotation=30, ha='right', color='#94a3b8')
        ax.set_yticklabels(le.classes_, color='#94a3b8')
        ax.set_xlabel('Predicted', color='#94a3b8')
        ax.set_ylabel('Actual', color='#94a3b8')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with tab2:
        report = classification_report(y_test, y_pred,
                                       target_names=le.classes_, output_dict=True)
        rdf = pd.DataFrame(report).transpose().round(3)
        st.dataframe(rdf, use_container_width=True)
        st.caption("support = number of test samples per class")

    with tab3:
        fig, ax = plt.subplots(figsize=(8, 6))
        fig.patch.set_facecolor('#0f172a'); ax.set_facecolor('#1e293b')
        for i, emotion in enumerate(le.classes_):
            fpr, tpr, _ = roc_curve((y_test==i).astype(int), y_prob[:,i])
            roc_val = auc(fpr, tpr)
            ax.plot(fpr, tpr, linewidth=2,
                    label=f"{EMOTION_EMOJI.get(emotion,'')} {emotion} (AUC={roc_val:.2f})",
                    color=EMOTION_COLORS.get(emotion,'gray'))
        ax.plot([0,1],[0,1],'--', color='#475569', alpha=0.6, label='Random')
        ax.set_xlabel('False Positive Rate', color='#94a3b8')
        ax.set_ylabel('True Positive Rate', color='#94a3b8')
        ax.set_title('ROC Curves — One-vs-Rest', fontweight='bold', color='white')
        ax.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='white')
        ax.tick_params(colors='#64748b')
        for sp in ax.spines.values(): sp.set_color('#334155')
        plt.tight_layout(); st.pyplot(fig); plt.close()


# ════════════════════════════════════════════════════════════
# PAGE: FEATURE IMPORTANCE
# ════════════════════════════════════════════════════════════
elif page == "⭐ Feature Importance":
    st.title("⭐ Feature Importance Analysis")

    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=feature_cols).sort_values(ascending=False)

    top_n = st.slider("Show top N features", 5, 47, 20)

    col1, col2 = st.columns([1.4, 1])
    with col1:
        fig, ax = plt.subplots(figsize=(8, top_n * 0.37 + 1))
        fig.patch.set_facecolor('#0f172a'); ax.set_facecolor('#1e293b')
        top_feats = feat_imp.head(top_n).sort_values(ascending=True)
        colors_bar = plt.cm.RdYlGn(np.linspace(0.25, 0.9, len(top_feats)))
        top_feats.plot(kind='barh', ax=ax, color=colors_bar, edgecolor='none')
        ax.set_title(f'Top {top_n} Feature Importances — {bundle["model_name"]}',
                     fontweight='bold', color='white')
        ax.set_xlabel('Importance Score', color='#94a3b8')
        ax.tick_params(colors='#94a3b8')
        for sp in ax.spines.values(): sp.set_color('#334155')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        st.markdown('<div class="section-title">Full Rankings</div>', unsafe_allow_html=True)
        feat_df = feat_imp.reset_index()
        feat_df.columns = ['Feature','Importance']
        feat_df['Importance'] = feat_df['Importance'].round(4)
        feat_df.insert(0, 'Rank', range(1, len(feat_df)+1))
        st.dataframe(feat_df, use_container_width=True, hide_index=True, height=500)


# ════════════════════════════════════════════════════════════
# PAGE: LIVE DEMO
# ════════════════════════════════════════════════════════════
elif page == "🎮 Live Demo":
    st.title("🎮 Live Emotion Demo — Type & Predict")
    st.markdown("Type in the box below. The app captures your keystroke timing and predicts your emotion.")
    st.markdown("---")

    # ── Session state init ────────────────────────────────────
    if "demo_features" not in st.session_state:
        st.session_state.demo_features = None
    if "demo_stats" not in st.session_state:
        st.session_state.demo_stats = {}

    # ── JS component: captures keystrokes, writes JSON into
    #    a hidden <textarea> that Streamlit can read via
    #    the st.text_area widget below ─────────────────────────
    from streamlit.components.v1 import html as st_html

    CAPTURE_HTML = """
<style>
  *{box-sizing:border-box;margin:0;padding:0;}
  body{background:transparent;font-family:sans-serif;}
  #typingArea{
    width:100%;min-height:120px;
    background:#1e293b;border:2px solid rgba(99,102,241,0.5);
    border-radius:12px;padding:14px;color:#e2e8f0;
    font-size:1rem;font-family:monospace;line-height:1.7;
    resize:vertical;outline:none;transition:border-color 0.2s;
  }
  #typingArea:focus{border-color:#6366f1;}
  #typingArea::placeholder{color:#475569;}
  .stats{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:10px;}
  .stat{background:#1e293b;border-radius:10px;padding:10px;text-align:center;border:1px solid rgba(255,255,255,0.07);}
  .sv{font-size:1.3rem;font-weight:700;color:#818cf8;font-family:monospace;}
  .sl{font-size:0.65rem;color:#64748b;margin-top:3px;text-transform:uppercase;letter-spacing:0.5px;}
  #outBox{
    width:100%;margin-top:10px;padding:10px;
    background:#0f172a;border:1px solid #334155;border-radius:8px;
    color:#94a3b8;font-size:0.75rem;font-family:monospace;
    resize:none;height:52px;
  }
  #copyBtn{
    margin-top:8px;width:100%;padding:12px;
    background:#6366f1;color:white;border:none;border-radius:10px;
    font-size:0.95rem;font-weight:700;cursor:pointer;transition:all 0.2s;
  }
  #copyBtn:hover{background:#4f46e5;transform:translateY(-1px);}
  #copyBtn:disabled{background:#334155;cursor:not-allowed;transform:none;}
  #statusMsg{margin-top:6px;font-size:0.8rem;color:#10b981;text-align:center;min-height:20px;}
</style>

<textarea id="typingArea" placeholder="Start typing here... (need 20+ keystrokes)" autofocus></textarea>

<div class="stats">
  <div class="stat"><div class="sv" id="sKeys">0</div><div class="sl">Keystrokes</div></div>
  <div class="stat"><div class="sv" id="sSpeed">—</div><div class="sl">Keys/sec</div></div>
  <div class="stat"><div class="sv" id="sDwell">—</div><div class="sl">Dwell ms</div></div>
  <div class="stat"><div class="sv" id="sErrors">0</div><div class="sl">Errors</div></div>
</div>

<p style="font-size:0.75rem;color:#64748b;margin-top:8px;">
  Step 1: Type above &nbsp;→&nbsp; Step 2: Click button &nbsp;→&nbsp; Step 3: Paste into box below &nbsp;→&nbsp; Step 4: Click Predict
</p>

<textarea id="outBox" readonly placeholder="Feature JSON will appear here after clicking the button..."></textarea>
<button id="copyBtn" disabled onclick="captureAndCopy()">🔮 Capture Features</button>
<div id="statusMsg"></div>

<script>
let keyEvents=[],startTime=null,errorCount=0,lastUpTime=null,lastDownTime=null;
const ta=document.getElementById('typingArea');

ta.addEventListener('keydown',e=>{
  const t=Date.now();
  if(!startTime)startTime=t;
  if(e.key==='Backspace'||e.key==='Delete')errorCount++;
  keyEvents.push({key:e.key,keyDown:t,keyUp:null,dwell:null,flight:null,
    d1d2:lastDownTime?t-lastDownTime:null});
  lastDownTime=t;
  tick();
});

ta.addEventListener('keyup',e=>{
  const t=Date.now();
  const ev=[...keyEvents].reverse().find(x=>x.key===e.key&&x.keyUp===null);
  if(ev){ev.keyUp=t;ev.dwell=t-ev.keyDown;ev.flight=lastUpTime?ev.keyDown-lastUpTime:null;}
  lastUpTime=t;
  tick();
});

function tick(){
  const n=keyEvents.length;
  document.getElementById('sKeys').textContent=n;
  document.getElementById('sErrors').textContent=errorCount;
  if(n>5&&startTime){
    const el=(Date.now()-startTime)/1000;
    document.getElementById('sSpeed').textContent=(n/el).toFixed(1);
  }
  const dw=keyEvents.map(e=>e.dwell).filter(d=>d&&d>0&&d<1000);
  if(dw.length) document.getElementById('sDwell').textContent=
    (dw.reduce((a,b)=>a+b,0)/dw.length).toFixed(0);
  document.getElementById('copyBtn').disabled=n<20;
  document.getElementById('copyBtn').textContent=
    n<20?`🔮 Keep typing... (${n}/20)`:'🔮 Capture Features';
}

function stat(arr){
  if(!arr||!arr.length)return{mean:0,std:0,median:0,min:0,max:0};
  const s=[...arr].sort((a,b)=>a-b);
  const m=arr.reduce((a,b)=>a+b,0)/arr.length;
  const sd=Math.sqrt(arr.map(x=>(x-m)**2).reduce((a,b)=>a+b,0)/arr.length);
  return{mean:m,std:sd,median:s[Math.floor(s.length/2)],min:s[0],max:s[s.length-1]};
}

function captureAndCopy(){
  const dwells=keyEvents.map(e=>e.dwell).filter(v=>v&&v>0&&v<3000);
  const flights=keyEvents.map(e=>e.flight).filter(v=>v&&v>0&&v<3000);
  const d1d2s=keyEvents.map(e=>e.d1d2).filter(v=>v&&v>0&&v<3000);
  const n=keyEvents.length;
  const elapsed=startTime?(Date.now()-startTime)/1000:1;
  const d=stat(dwells),f=stat(flights),d2=stat(d1d2s);

  const feats={
    keystroke_count:n,
    D1U1_mean:+d.mean.toFixed(2),D1U1_std:+d.std.toFixed(2),D1U1_median:+d.median.toFixed(2),D1U1_min:+d.min.toFixed(2),D1U1_max:+d.max.toFixed(2),
    U1D2_mean:+f.mean.toFixed(2),U1D2_std:+f.std.toFixed(2),U1D2_median:+f.median.toFixed(2),U1D2_min:+f.min.toFixed(2),U1D2_max:+f.max.toFixed(2),
    D1D2_mean:+d2.mean.toFixed(2),D1D2_std:+d2.std.toFixed(2),D1D2_median:+d2.median.toFixed(2),D1D2_min:+d2.min.toFixed(2),D1D2_max:+d2.max.toFixed(2),
    D1U2_mean:+((d.mean+f.mean)/2).toFixed(2),D1U2_std:+((d.std+f.std)/2).toFixed(2),
    D1U2_median:+((d.median+f.median)/2).toFixed(2),D1U2_min:+Math.min(d.min,f.min).toFixed(2),D1U2_max:+Math.max(d.max,f.max).toFixed(2),
    U1U2_mean:+(d2.mean*0.9).toFixed(2),U1U2_std:+(d2.std*0.9).toFixed(2),U1U2_median:+(d2.median*0.9).toFixed(2),U1U2_min:+d2.min.toFixed(2),U1U2_max:+d2.max.toFixed(2),
    D1U3_mean:+(d.mean*1.4).toFixed(2),D1U3_std:+(d.std*1.2).toFixed(2),D1U3_median:+(d.median*1.4).toFixed(2),D1U3_min:+d.min.toFixed(2),D1U3_max:+(d.max*1.4).toFixed(2),
    D1D3_mean:+(d2.mean*1.4).toFixed(2),D1D3_std:+(d2.std*1.2).toFixed(2),D1D3_median:+(d2.median*1.4).toFixed(2),D1D3_min:+d2.min.toFixed(2),D1D3_max:+(d2.max*1.4).toFixed(2),
    delFreq_sum:errorCount,delFreq_mean:+(errorCount/Math.max(1,elapsed)).toFixed(4),leftFreq_sum:0,
    TotTime_mean:+(elapsed*1000).toFixed(0),typistType_enc:1,gender_enc:0,ageRange_enc:1,pcTime_enc:2,
    typing_speed_proxy:+(n/elapsed).toFixed(3),error_rate:+(errorCount/Math.max(1,n)).toFixed(4),
    rhythm_variance:+f.std.toFixed(2)
  };

  const json=JSON.stringify(feats);
  document.getElementById('outBox').value=json;

  // Copy to clipboard
  navigator.clipboard.writeText(json).then(()=>{
    document.getElementById('statusMsg').textContent='✅ Copied! Now paste into the box below and click Predict.';
  }).catch(()=>{
    document.getElementById('statusMsg').textContent='⚠ Select all text in the box above and copy manually (Ctrl+A, Ctrl+C).';
  });
}
</script>
"""

    st.markdown('<div class="section-title">⌨️ Type Here</div>', unsafe_allow_html=True)
    st.info('💡 **How to use:** Type below → Click **Capture Features** → Copy the JSON → Paste into the text box → Click **Predict Emotion**')

    st_html(CAPTURE_HTML, height=380, scrolling=False)

    st.markdown("---")
    st.markdown('<div class="section-title">📋 Paste Features & Predict</div>', unsafe_allow_html=True)

    col_paste, col_result = st.columns([1, 1])

    with col_paste:
        json_input = st.text_area(
            "Paste the copied feature JSON here:",
            height=120,
            placeholder='{"keystroke_count": 229, "D1U1_mean": 221.0, ...}',
            key="json_paste"
        )
        predict_clicked = st.button("🔮 Predict Emotion", use_container_width=True, type="primary")

        if predict_clicked and json_input.strip():
            try:
                import json as json_lib
                feat_dict_raw = json_lib.loads(json_input.strip())
                # Build ordered feature vector
                feat_vec = [float(feat_dict_raw.get(c, 0.0) or 0.0) for c in feature_cols]
                X_input  = np.array(feat_vec).reshape(1, -1)
                X_scaled = scaler.transform(X_input)
                pred_enc  = model.predict(X_scaled)[0]
                pred_prob = model.predict_proba(X_scaled)[0]
                emotion   = le.inverse_transform([pred_enc])[0]
                confidence = pred_prob[pred_enc] * 100
                all_probs  = {le.classes_[i]: round(float(p)*100, 1) for i,p in enumerate(pred_prob)}
                st.session_state.demo_features = {
                    "emotion": emotion, "confidence": confidence, "all_probs": all_probs
                }
            except Exception as e:
                st.error(f"Could not parse features: {e}. Make sure you pasted the full JSON from the capture box.")

        st.markdown("---")
        st.markdown("**Or use quick preset values to test the model:**")
        preset = st.selectbox("Load a preset typing profile:", [
            "— Select a preset —",
            "Slow & careful (Calm-like)",
            "Fast & aggressive (Angry-like)",
            "Many errors & medium speed (Stressed-like)",
            "Fast & smooth (Happy-like)",
        ])
        if preset != "— Select a preset —" and st.button("Load Preset & Predict", use_container_width=True):
            presets = {
                "Slow & careful (Calm-like)":          dict(d1u1=110, u1d2=165, d1d2=230, speed=3.5, d1u1_std=20, u1d2_std=30, errors=0.01, keycount=60),
                "Fast & aggressive (Angry-like)":      dict(d1u1=75,  u1d2=110, d1d2=170, speed=5.8, d1u1_std=45, u1d2_std=65, errors=0.12, keycount=80),
                "Many errors & medium speed (Stressed-like)": dict(d1u1=90, u1d2=138, d1d2=200, speed=4.3, d1u1_std=55, u1d2_std=75, errors=0.22, keycount=70),
                "Fast & smooth (Happy-like)":          dict(d1u1=82,  u1d2=128, d1d2=190, speed=5.0, d1u1_std=25, u1d2_std=35, errors=0.03, keycount=75),
            }
            p = presets[preset]
            d1u1, u1d2, d1d2 = p["d1u1"], p["u1d2"], p["d1d2"]
            speed, d1u1_std, u1d2_std = p["speed"], p["d1u1_std"], p["u1d2_std"]
            errors, keycount = p["errors"], p["keycount"]
            feat_dict = {col: 0.0 for col in feature_cols}
            feat_dict.update({
                'keystroke_count':float(keycount),
                'D1U1_mean':d1u1,'D1U1_std':d1u1_std,'D1U1_median':d1u1,'D1U1_min':max(0,d1u1-d1u1_std),'D1U1_max':d1u1+d1u1_std*2,
                'U1D2_mean':u1d2,'U1D2_std':u1d2_std,'U1D2_median':u1d2,'U1D2_min':max(0,u1d2-u1d2_std),'U1D2_max':u1d2+u1d2_std*2,
                'D1D2_mean':d1d2,'D1D2_std':u1d2_std*1.1,'D1D2_median':d1d2,'D1D2_min':max(0,d1d2-u1d2_std),'D1D2_max':d1d2+u1d2_std*2,
                'D1U2_mean':(d1u1+u1d2)/2,'D1U3_mean':d1u1*1.4,'D1D3_mean':d1d2*1.4,'U1U2_mean':d1d2*0.9,
                'D1U2_std':(d1u1_std+u1d2_std)/2,'D1U3_std':d1u1_std*1.2,'D1D3_std':u1d2_std*1.2,'U1U2_std':u1d2_std*0.9,
                'D1U2_median':(d1u1+u1d2)/2,'D1U3_median':d1u1*1.4,'D1D3_median':d1d2*1.4,'U1U2_median':d1d2*0.9,
                'D1U2_min':min(d1u1,u1d2),'D1U3_min':d1u1,'D1D3_min':d1d2,'U1U2_min':d1d2,
                'D1U2_max':max(d1u1,u1d2)+u1d2_std,'D1U3_max':d1u1*1.8,'D1D3_max':d1d2*1.8,'U1U2_max':d1d2*1.5,
                'typing_speed_proxy':speed,'error_rate':errors,'rhythm_variance':u1d2_std,
                'TotTime_mean':(float(keycount)/max(speed,0.1))*1000,
                'delFreq_sum':errors*keycount,'delFreq_mean':errors,'leftFreq_sum':0,
                'typistType_enc':1,'gender_enc':0,'ageRange_enc':1,'pcTime_enc':2,
            })
            X_input  = np.array([feat_dict.get(c,0.0) for c in feature_cols]).reshape(1,-1)
            X_scaled = scaler.transform(X_input)
            pred_enc  = model.predict(X_scaled)[0]
            pred_prob = model.predict_proba(X_scaled)[0]
            emotion   = le.inverse_transform([pred_enc])[0]
            confidence = pred_prob[pred_enc]*100
            all_probs  = {le.classes_[i]:round(float(p)*100,1) for i,p in enumerate(pred_prob)}
            st.session_state.demo_features = {"emotion":emotion,"confidence":confidence,"all_probs":all_probs}

    with col_result:
        st.markdown('<div class="section-title">🔮 Prediction Result</div>', unsafe_allow_html=True)
        res = st.session_state.demo_features
        if res:
            ecol = EMOTION_COLORS.get(res["emotion"], "#6366f1")
            st.markdown(f"""
            <div style="background:#1e293b;border:2px solid {ecol};border-radius:16px;
                        padding:28px;text-align:center;margin-bottom:16px;">
              <div style="font-size:3rem">{EMOTION_EMOJI[res["emotion"]]}</div>
              <div style="font-size:2rem;font-weight:700;color:{ecol};margin-top:8px">{res["emotion"]}</div>
              <div style="color:#94a3b8;font-size:0.85rem;margin-top:6px">
                Confidence: <strong style="color:white">{res["confidence"]:.1f}%</strong>
              </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("**Probability per emotion:**")
            for em in EMOTIONS:
                p = res["all_probs"].get(em, 0)
                col_bar = EMOTION_COLORS[em]
                st.markdown(f"""
                <div style="margin-bottom:8px">
                  <div style="display:flex;justify-content:space-between;font-size:0.82rem;font-weight:600;margin-bottom:4px">
                    <span>{EMOTION_EMOJI[em]} {em}</span>
                    <span style="color:{col_bar}">{p}%</span>
                  </div>
                  <div style="background:#0f172a;height:8px;border-radius:4px;overflow:hidden">
                    <div style="width:{p}%;height:100%;background:{col_bar};border-radius:4px"></div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:#1e293b;border:2px solid rgba(255,255,255,0.08);
                        border-radius:16px;padding:40px;text-align:center;color:#475569;">
              <div style="font-size:2.5rem">⌨️</div>
              <div style="margin-top:12px;font-size:1rem">Type above, capture features,<br>paste JSON, and click Predict</div>
            </div>
            """, unsafe_allow_html=True)

