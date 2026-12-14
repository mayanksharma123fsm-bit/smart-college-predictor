import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Smart College Predictor | MP-DTE 2026",
    page_icon="🎓",
    layout="centered",  # Mobile aur Desktop dono ke liye best balance
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CSS FOR RESPONSIVE UI (MOBILE + DESKTOP) ---
st.markdown("""
<style>
    /* Main layout spacing */
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        padding-left: 1rem;
        padding-right: 1rem;
        max-width: 960px;
    }
    
    /* Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        padding: 24px 28px;
        border-radius: 16px;
        color: white;
        margin-bottom: 20px;
        box-shadow: 0 10px 25px -5px rgba(59, 130, 246, 0.3);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1rem;
        opacity: 0.92;
        margin-top: 6px;
        margin-bottom: 0;
    }

    /* Responsive KPI Metric Cards */
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 14px 10px;
        height: 100px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        margin-bottom: 8px;
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 800;
        line-height: 1.1;
        margin: 0;
        color: #111827;
    }
    .metric-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        color: #4b5563;
        margin-top: 6px;
    }

    /* College Recommendation Cards */
    .college-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-left: 5px solid #3b82f6;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }
    .college-card.safe { border-left-color: #10b981; }
    .college-card.moderate { border-left-color: #f59e0b; }
    .college-card.dream { border-left-color: #ef4444; }
    
    .card-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 10px;
        margin-bottom: 6px;
    }
    .college-name {
        font-size: 1.05rem;
        font-weight: 700;
        color: #1f2937;
        line-height: 1.3;
    }
    .chance-badge {
        font-weight: 700;
        font-size: 0.82rem;
        color: #111827;
        background: #f3f4f6;
        padding: 3px 8px;
        border-radius: 20px;
        white-space: nowrap;
        flex-shrink: 0;
    }
    .college-meta {
        font-size: 0.85rem;
        color: #4b5563;
        margin-bottom: 8px;
    }
    .branch-pill {
        display: inline-block;
        background: #eff6ff;
        color: #1e40af;
        border: 1px solid #dbeafe;
        padding: 4px 9px;
        border-radius: 6px;
        font-size: 0.8rem;
        margin-right: 5px;
        margin-top: 5px;
        font-weight: 500;
    }

    /* Mobile Specific Adjustments */
    @media (max-width: 768px) {
        .hero-box {
            padding: 18px 20px;
            border-radius: 12px;
            margin-bottom: 16px;
        }
        .hero-title {
            font-size: 1.45rem;
        }
        .hero-subtitle {
            font-size: 0.88rem;
        }
        .metric-card {
            height: 88px;
            padding: 10px 8px;
        }
        .metric-value {
            font-size: 1.5rem;
        }
        .metric-label {
            font-size: 0.72rem;
        }
        .college-card {
            padding: 14px;
        }
        .college-name {
            font-size: 0.98rem;
        }
        .stButton > button {
            min-height: 46px;
            font-size: 1rem !important;
        }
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

# --- MAIN SCREEN INPUT CARD (Mobile & Desktop Friendly) ---
with st.container(border=True):
    st.markdown("### 🧑‍🎓 Student Profile")
    
    with st.form("predictor_form"):
        col1, col2 = st.columns(2)
        with col1:
            student_rank = st.number_input(
                "JEE Mains CRL Rank",
                min_value=1,
                max_value=1500000,
                value=140000,
                step=1000,
                help="Enter your All India Common Rank List (CRL) rank"
            )
            domicile = st.selectbox("Domicile State", ["Madhya Pradesh", "Outside MP"])
            
        with col2:
            sub_col1, sub_col2 = st.columns(2)
            with sub_col1:
                category = st.selectbox("Category", ["OPEN", "OBC", "EWS", "SC", "ST"])
            with sub_col2:
                gender_ui = st.selectbox("Gender", ["Male", "Female"])
            round_name = st.selectbox("Counselling Round", ["Round 1", "Round 2"])
            
        predict_btn = st.form_submit_button("🚀 Predict Eligible Colleges", type="primary", use_container_width=True)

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
    st.info("💡 **Guide:** Fill your JEE rank and details above, then tap **Predict Eligible Colleges**. **Safe** = high chance, **Moderate** = close to rank, **Dream** = ambitious.")

else:
    results_df = st.session_state['results']
    
    if results_df.empty:
        st.warning("⚠️ No eligible colleges found for this rank. Please adjust your rank or category filters.")
    else:
        st.markdown("### 📊 Prediction Summary")
        
        # 1. KPI Summary Row (2x2 Grid works cleanly on mobile & desktop)
        total_colleges = len(results_df)
        safe_count = len(results_df[results_df['Chance'] == 'Safe'])
        mod_count = len(results_df[results_df['Chance'] == 'Moderate'])
        dream_count = len(results_df[results_df['Chance'] == 'Dream'])

        row1_c1, row1_c2 = st.columns(2)
        with row1_c1:
            st.markdown(f'<div class="metric-card"><p class="metric-value" style="color:#2563eb;">{total_colleges}</p><p class="metric-label">Total Colleges</p></div>', unsafe_allow_html=True)
        with row1_c2:
            st.markdown(f'<div class="metric-card"><p class="metric-value" style="color:#10b981;">{safe_count}</p><p class="metric-label">🟢 Safe Options</p></div>', unsafe_allow_html=True)

        row2_c1, row2_c2 = st.columns(2)
        with row2_c1:
            st.markdown(f'<div class="metric-card"><p class="metric-value" style="color:#f59e0b;">{mod_count}</p><p class="metric-label">🟡 Moderate</p></div>', unsafe_allow_html=True)
        with row2_c2:
            st.markdown(f'<div class="metric-card"><p class="metric-value" style="color:#ef4444;">{dream_count}</p><p class="metric-label">🔴 Dream</p></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # 2. Filters & Search Bar (Collapsible on mobile so results stay visible)
        with st.expander("🔍 Search & Filter Results", expanded=True):
            search_query = st.text_input("Search College, Branch, or City", placeholder="e.g., CSE, SGSITS, Indore, IT...")
            f1, f2 = st.columns(2)
            with f1:
                chance_filter = st.multiselect("Admission Chance", ["Safe", "Moderate", "Dream"], default=[])
            with f2:
                cities = sorted(results_df['City'].unique().tolist())
                city_filter = st.multiselect("City", cities, default=[])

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

        # 3. Tabs (Cards View FIRST so mobile users see clean cards immediately)
        tab1, tab2 = st.tabs(["🗂️ College Cards (Recommended)", "📋 Table View"])

        with tab1:
            if filtered.empty:
                st.info("No colleges match the selected filters.")
            else:
                st.caption(f"Showing top {min(25, len(filtered))} of {len(filtered)} matching institutes:")
                for _, row in filtered.head(25).iterrows():
                    chance_cls = row['Chance'].lower()
                    badge_icon = "🟢" if chance_cls == "safe" else ("🟡" if chance_cls == "moderate" else "🔴")
                    branches_html = "".join([f'<span class="branch-pill">{b.strip()}</span>' for b in row['Eligible Branches'].split(',')])
                    
                    st.markdown(f"""
                    <div class="college-card {chance_cls}">
                        <div class="card-header">
                            <div class="college-name">{row['College Name']}</div>
                            <span class="chance-badge">{badge_icon} {row['Chance']}</span>
                        </div>
                        <div class="college-meta">📍 {row['City']} &nbsp;•&nbsp; 📊 Est. Cutoff: <b>{row['Best Cutoff']:,}</b></div>
                        <div>{branches_html}</div>
                    </div>
                    """, unsafe_allow_html=True)

        with tab2:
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

        # Download button accessible cleanly at the bottom
        if not filtered.empty:
            csv = filtered.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download College List (CSV)",
                data=csv,
                file_name=f"Smart_College_Predictor_Rank_{st.session_state.get('searched_rank', '')}.csv",
                mime="text/csv",
                use_container_width=True
            )
