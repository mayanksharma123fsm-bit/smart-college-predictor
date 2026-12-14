import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Smart College Predictor | MP-DTE 2026",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS FOR MODERN UI ---
st.markdown("""
<style>
    /* Main layout spacing - Fixed top clipping */
    .block-container {
        padding-top: 3.8rem !important;
        padding-bottom: 2rem !important;
    }
    
    /* Clean transparent header bar */
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }
    
    /* Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        padding: 28px 32px;
        border-radius: 16px;
        color: white;
        margin-top: 8px;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(59, 130, 246, 0.3);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        opacity: 0.92;
        margin-top: 6px;
        margin-bottom: 0;
    }

    /* Uniform Metric Cards (Fixed Height & Single-Line Labels) */
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 16px 12px;
        height: 112px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }
    .metric-value {
        font-size: 1.85rem;
        font-weight: 800;
        line-height: 1.1;
        margin: 0;
        color: #111827;
    }
    .metric-label {
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        color: #4b5563;
        margin-top: 8px;
        white-space: nowrap;
    }

    /* College Recommendation Cards */
    .college-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-left: 5px solid #3b82f6;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }
    .college-card.safe { border-left-color: #10b981; }
    .college-card.moderate { border-left-color: #f59e0b; }
    .college-card.dream { border-left-color: #ef4444; }
    
    .college-name {
        font-size: 1.1rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 4px;
    }
    .college-meta {
        font-size: 0.88rem;
        color: #4b5563;
        margin-bottom: 8px;
    }
    .branch-pill {
        display: inline-block;
        background: #f3f4f6;
        color: #374151;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.82rem;
        margin-right: 6px;
        margin-top: 4px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD SAVED MODEL ---
@st.cache_resource
def load_model():
    return joblib.load('mpdte_final_model.pkl')

try:
    data = load_model()
    pipeline = data['pipeline']
    master_catalog = data['master_catalog']
    hist_stats = data['hist_stats']
    overall_med = data['overall_med']
    group_keys = data['group_keys']
    feature_cols = data['feature_cols']
except Exception as e:
    st.error(f"Failed to load model file: {e}")
    st.stop()

# --- HERO HEADER ---
st.markdown("""
<div class="hero-box">
    <p class="hero-title">🎓 Smart College Predictor (2026)</p>
    <p class="hero-subtitle">AI-Powered MP-DTE B.Tech Admission & Cutoff Forecasting System</p>
</div>
""", unsafe_allow_html=True)

# --- SIDEBAR: STUDENT INPUTS ---
with st.sidebar:
    st.markdown("### 🧑‍🎓 Student Profile")
    st.caption("Enter your JEE Mains and counselling details below:")
    
    student_rank = st.number_input(
        "JEE Mains CRL Rank",
        min_value=1,
        max_value=1500000,
        value=140000,
        step=1000,
        help="Enter your All India Common Rank List (CRL) rank"
    )
    
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        category = st.selectbox("Category", ["OPEN", "OBC", "EWS", "SC", "ST"])
    with col_s2:
        gender_ui = st.selectbox("Gender", ["Male", "Female"])
        
    domicile = st.selectbox("Domicile State", ["Madhya Pradesh", "Outside MP"])
    round_name = st.selectbox("Counselling Round", ["Round 1", "Round 2"])
    
    st.markdown("---")
    predict_btn = st.button("🚀 Predict Eligible Colleges", type="primary", use_container_width=True)
    
    st.markdown("---")
    st.info("💡 **Guide:** **Safe** indicates high admission probability, **Moderate** matches your rank range, and **Dream** represents ambitious choices.")

# Map UI Gender for dataset compatibility
model_gender = "Gender-Neutral" if gender_ui == "Male" else "Female"

# --- PREDICTION LOGIC ---
if predict_btn:
    with st.spinner("Analyzing historical cutoffs and predicting eligible colleges..."):
        query_df = master_catalog.copy()
        query_df['Category'] = category
        query_df['Domicile_State'] = domicile
        query_df['Gender'] = model_gender
        query_df['Round'] = round_name
        query_df['Year'] = 2026

        query_df = query_df.merge(hist_stats, on=group_keys, how='left')
        query_df['Historical_Median_Rank'] = query_df['Historical_Median_Rank'].fillna(overall_med)

        pred_log = pipeline.predict(query_df[feature_cols])
        query_df['Predicted_Closing_Rank'] = np.expm1(pred_log).round(0).astype(int)

        eligible_df = query_df[query_df['Predicted_Closing_Rank'] >= (student_rank * 0.85)].copy()

        if eligible_df.empty:
            st.session_state['results'] = pd.DataFrame()
        else:
            def assign_chance(cutoff):
                if cutoff >= student_rank * 1.15:
                    return 'Safe'
                elif cutoff >= student_rank:
                    return 'Moderate'
                else:
                    return 'Dream'

            eligible_df['Chance'] = eligible_df['Predicted_Closing_Rank'].apply(assign_chance)

            eligible_df = eligible_df.sort_values(by='Predicted_Closing_Rank', ascending=True)
            grouped = eligible_df.groupby(['Institute_Name', 'Location'], as_index=False).agg(
                Eligible_Branches=('Branch', lambda x: ', '.join(dict.fromkeys(x))),
                Best_Cutoff=('Predicted_Closing_Rank', 'min'),
                Chance=('Chance', 'first')
            )

            chance_order = {'Safe': 1, 'Moderate': 2, 'Dream': 3}
            grouped['Chance_Rank'] = grouped['Chance'].map(chance_order)
            
            final_output = (
                grouped.sort_values(by=['Chance_Rank', 'Best_Cutoff'], ascending=[True, True])
                .drop(columns=['Chance_Rank'])
            )
            final_output.columns = ['College Name', 'City', 'Eligible Branches', 'Best Cutoff', 'Chance']
            
            st.session_state['results'] = final_output
            st.session_state['searched_rank'] = student_rank

# --- DISPLAY RESULTS ---
if 'results' not in st.session_state:
    st.markdown("""
    <div style="text-align: center; padding: 50px 20px; background: #1e293b; border-radius: 14px; border: 1px dashed #475569;">
        <h3 style="color: #f8fafc; margin-bottom: 8px;">👈 Enter Your Details in the Sidebar</h3>
        <p style="color: #94a3b8; max-width: 520px; margin: 0 auto;">
            Select your JEE CRL rank, category, and domicile state, then click <b>"Predict Eligible Colleges"</b> to generate your personalized college list.
        </p>
    </div>
    """, unsafe_allow_html=True)

else:
    results_df = st.session_state['results']
    
    if results_df.empty:
        st.warning("⚠️ No eligible colleges found for this rank. Please adjust your rank or category filters.")
    else:
        # 1. KPI Summary Row (Aligned Cards)
        total_colleges = len(results_df)
        safe_count = len(results_df[results_df['Chance'] == 'Safe'])
        mod_count = len(results_df[results_df['Chance'] == 'Moderate'])
        dream_count = len(results_df[results_df['Chance'] == 'Dream'])

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f'<div class="metric-card"><p class="metric-value" style="color:#2563eb;">{total_colleges}</p><p class="metric-label">Total Colleges</p></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><p class="metric-value" style="color:#10b981;">{safe_count}</p><p class="metric-label">🟢 Safe</p></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-card"><p class="metric-value" style="color:#f59e0b;">{mod_count}</p><p class="metric-label">🟡 Moderate</p></div>', unsafe_allow_html=True)
        with m4:
            st.markdown(f'<div class="metric-card"><p class="metric-value" style="color:#ef4444;">{dream_count}</p><p class="metric-label">🔴 Dream</p></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # 2. Filters & Search Bar
        f1, f2, f3 = st.columns([2, 1.5, 1.5])
        with f1:
            search_query = st.text_input("🔍 Search College, Branch, or City", placeholder="e.g., CSE, SGSITS, Indore, IT...")
        with f2:
            chance_filter = st.multiselect("Filter by Admission Chance", ["Safe", "Moderate", "Dream"], default=[])
        with f3:
            cities = sorted(results_df['City'].unique().tolist())
            city_filter = st.multiselect("Filter by City", cities, default=[])

        filtered = results_df.copy()
        if chance_filter:
            filtered = filtered[filtered['Chance'].isin(chance_filter)]
        if city_filter:
            filtered = filtered[filtered['City'].isin(city_filter)]
        if search_query:
            q = search_query.lower()
            filtered = filtered[
                filtered['College Name'].str.lower().str.contains(q) |
                filtered['Eligible Branches'].str.lower().str.contains(q) |
                filtered['City'].str.lower().str.contains(q)
            ]

        # 3. Tabs for Table View & Card View
        tab1, tab2 = st.tabs(["📋 Detailed Table View", "🗂️ Top Recommendations (Cards)"])

        with tab1:
            badge_map = {'Safe': '🟢 Safe', 'Moderate': '🟡 Moderate', 'Dream': '🔴 Dream'}
            display_df = filtered.copy()
            display_df['Chance'] = display_df['Chance'].map(badge_map)

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "College Name": st.column_config.TextColumn("🏛️ Institute Name", width="large"),
                    "City": st.column_config.TextColumn("📍 City", width="small"),
                    "Eligible Branches": st.column_config.TextColumn("💻 Eligible Branches", width="large"),
                    "Best Cutoff": st.column_config.NumberColumn("📊 Est. Closing Rank", format="%d"),
                    "Chance": st.column_config.TextColumn("🎯 Admission Chance", width="small"),
                }
            )

            csv = filtered.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download College List (CSV)",
                data=csv,
                file_name=f"Smart_College_Predictor_Rank_{st.session_state.get('searched_rank', '')}.csv",
                mime="text/csv",
            )

        with tab2:
            if filtered.empty:
                st.info("No colleges match the selected filters.")
            else:
                st.caption(f"Displaying top {min(20, len(filtered))} matching institutes:")
                for _, row in filtered.head(20).iterrows():
                    chance_cls = row['Chance'].lower()
                    badge_icon = "🟢" if chance_cls == "safe" else ("🟡" if chance_cls == "moderate" else "🔴")
                    branches_html = "".join([f'<span class="branch-pill">{b.strip()}</span>' for b in row['Eligible Branches'].split(',')])
                    
                    st.markdown(f"""
                    <div class="college-card {chance_cls}">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <div class="college-name">{row['College Name']}</div>
                            <span style="font-weight: 700; font-size: 0.9rem; color: #111827;">{badge_icon} {row['Chance']}</span>
                        </div>
                        <div class="college-meta">📍 {row['City']} &nbsp;|&nbsp; 📊 Estimated Closing Rank: <b>{row['Best Cutoff']:,}</b></div>
                        <div>{branches_html}</div>
                    </div>
                    """, unsafe_allow_html=True)
