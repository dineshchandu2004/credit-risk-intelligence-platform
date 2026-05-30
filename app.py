import os
import sys
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add the project root directory to the python path to resolve imports correctly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.utils import config
from src.utils.helpers import format_currency, format_percent, format_age, format_employment
from src.data.loader import load_data, hydrate_sqlite_db
from src.ml.train import run_training_pipeline
from src.ml.evaluate import evaluate_model
from src.ml.predict import score_applicant, load_pipeline
from src.ml.rules import CreditRulesEngine
from src.talk_to_data.nl_to_sql import NaturalLanguageToSQL

# Page Configuration
st.set_page_config(
    page_title="NEOSTATS - AI Credit Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Elegant Dark Glassmorphism Backgrounds */
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #151922 100%);
    }
    
    /* Styled Metric Cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        padding: 20px;
        text-align: left;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(5px);
        -webkit-backdrop-filter: blur(5px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(0, 255, 127, 0.3);
    }
    
    .metric-title {
        font-size: 0.9rem;
        color: #8a99ad;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 8px;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 4px;
    }
    
    .metric-delta {
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .delta-up { color: #00ff7f; }
    .delta-down { color: #ff4d4d; }
    
    /* Section dividers */
    .divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(0, 255, 127, 0.4), transparent);
        margin: 2rem 0;
    }
    
    /* Header Gradient */
    .gradient-text {
        background: linear-gradient(90deg, #00ff7f 0%, #00d2ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to check if trained model exists
def is_model_trained() -> bool:
    return os.path.exists(config.MODEL_PATH) and os.path.exists(config.METRICS_PATH)

# ================= PAGE: NOT TRAINED STATE =================
if not is_model_trained():
    st.markdown("<h1 class='gradient-text' style='text-align:center; margin-top:50px;'>🛡️ AI-Powered Credit Risk Intelligence</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align:center; color:#8a99ad;'>Assignment Submission Platform</h3>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.info("👋 **Welcome! The Credit Risk Model and Database have not been compiled yet.**")
        st.write("""
        To launch this state-of-the-art credit risk pipeline, click the button below. This will automatically:
        1. Generate a high-fidelity synthetic **Home Credit Default Risk** dataset in `data/application_train.csv`.
        2. Hydrate an in-memory/local **SQLite Database** with full applicant schemas for the conversational chatbot.
        3. Fit categorical encoders, transform financial ratios, and compile features.
        4. Train a **class-balanced Gradient Boosting model** with cross-validation.
        5. Evaluate the model, compiling AUC metrics and saving weights to `models/model.joblib`.
        """)
        
        if st.button("🚀 Train ML Pipeline & Hydrate Database", use_container_width=True):
            with st.spinner("Executing pipeline modules... (Training Gradient Boosting Model, Calculating AUC)..."):
                try:
                    # 1 & 2 & 3. Preprocess and train
                    train_results = run_training_pipeline()
                    # 4. Evaluate
                    evaluate_model(
                        train_results['pipeline_artifact']['model'],
                        train_results['X_test'],
                        train_results['y_test']
                    )
                    st.success("🎉 ML Pipeline compiled and SQLite DB hydrated successfully!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Pipeline error: {e}")
                    st.exception(e)
    st.stop()

# ================= LOAD CORE PLATFORM ARTIFACTS =================
@st.cache_resource
def get_cached_pipeline():
    return load_pipeline()

@st.cache_data
def get_cached_metrics():
    import json
    with open(config.METRICS_PATH, 'r') as f:
        return json.load(f)

@st.cache_data
def get_cached_df():
    return load_data()

# Fetch cached items
pipeline_dict = get_cached_pipeline()
metrics_dict = get_cached_metrics()
raw_df = get_cached_df()
preprocessor = pipeline_dict['preprocessor']
rules_engine = CreditRulesEngine()

# Configure SQL Chatbot client
@st.cache_resource
def get_chatbot_runner():
    return NaturalLanguageToSQL()

chatbot = get_chatbot_runner()

# ================= SIDEBAR & NAVIGATION =================
st.sidebar.image("https://img.icons8.com/nolan/96/shield.png", width=80)
st.sidebar.markdown("<h2 style='margin-top:0px;'>NEOSTATS</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='color:#8a99ad; font-size:0.9rem;'>AI Credit Risk Platform</p>", unsafe_allow_html=True)
st.sidebar.markdown("<hr style='margin:10px 0; opacity:0.15;' />", unsafe_allow_html=True)

menu_options = [
    "📈 Executive Dashboard",
    "📊 Exploratory Data Analysis",
    "🔍 Applicant Risk Assessor",
    "📋 Business Rules Engine",
    "💬 Talk-to-Data Chatbot"
]
choice = st.sidebar.radio("Navigate Module", menu_options)

st.sidebar.markdown("<hr style='margin:20px 0; opacity:0.15;' />", unsafe_allow_html=True)
st.sidebar.markdown("### System Health")
st.sidebar.success("Database: SQLite Connected")
st.sidebar.success("Model: Gradient Boosting Active")
if config.GEMINI_API_KEY:
    st.sidebar.success("Generative AI: Gemini API Online")
else:
    st.sidebar.warning("Generative AI: Fallback Mock Active")

# ================= DASHBOARD VIEW =================
if choice == "📈 Executive Dashboard":
    st.markdown("<h1 class='gradient-text'>📈 Credit Risk Intelligence Executive Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8a99ad;'>Real-time metrics, default risk assessment, and validation AUC performance benchmarks.</p>", unsafe_allow_html=True)
    
    # Core statistics calculation
    total_apps = len(raw_df)
    default_rate = raw_df['TARGET'].mean()
    avg_income = raw_df['AMT_INCOME_TOTAL'].mean()
    avg_credit = raw_df['AMT_CREDIT'].mean()
    
    # HTML Layout for sleek KPI cards
    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
    with col_kpi1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Total Applications</div>
            <div class="metric-value">{total_apps:,}</div>
            <div class="metric-delta delta-up">⚡ Production Active</div>
        </div>
        """, unsafe_allow_html=True)
    with col_kpi2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Default Rate</div>
            <div class="metric-value">{default_rate*100:.2f}%</div>
            <div class="metric-delta delta-down">⚠️ Target ~8.0% Imbalance</div>
        </div>
        """, unsafe_allow_html=True)
    with col_kpi3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Average Income</div>
            <div class="metric-value">{format_currency(avg_income)}</div>
            <div class="metric-delta delta-up">📈 Robust Distribution</div>
        </div>
        """, unsafe_allow_html=True)
    with col_kpi4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Average Credit</div>
            <div class="metric-value">{format_currency(avg_credit)}</div>
            <div class="metric-delta delta-up">💼 Active Portfolios</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    st.subheader("Model Performance & Validation Metrics")
    
    col_m1, col_m2 = st.columns([1, 2])
    with col_m1:
        st.write("The credit scoring model leverages Scikit-learn's `HistGradientBoostingClassifier` with native class weights. Below are the out-of-sample metrics calculated during training.")
        
        # Display nicely in metric boxes
        roc_auc = metrics_dict.get('roc_auc', 0.0)
        pr_auc = metrics_dict.get('pr_auc', 0.0)
        precision = metrics_dict.get('precision', 0.0)
        recall = metrics_dict.get('recall', 0.0)
        f1_score = metrics_dict.get('f1_score', 0.0)
        
        st.metric("ROC-AUC Score", f"{roc_auc:.4f}", help="Standard evaluation metric for binary risk models.")
        st.metric("PR-AUC Score (Average Precision)", f"{pr_auc:.4f}", help="Crucial metric evaluating recall and precision under class imbalances.")
        st.metric("Model F1-Score", f"{f1_score:.4f}")
        
    with col_m2:
        # Plot Confusion Matrix
        cm = metrics_dict.get('confusion_matrix', {})
        cm_data = [[cm['tn'], cm['fp']], [cm['fn'], cm['tp']]]
        
        fig_cm = px.imshow(
            cm_data,
            x=['Predicted Healthy', 'Predicted Default'],
            y=['Actual Healthy', 'Actual Default'],
            text_auto=True,
            color_continuous_scale='Mint',
            title="Out-of-Sample Confusion Matrix"
        )
        fig_cm.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#ffffff',
            title_font_size=18
        )
        st.plotly_chart(fig_cm, use_container_width=True)

# ================= EXPLORATORY DATA ANALYSIS =================
elif choice == "📊 Exploratory Data Analysis":
    st.markdown("<h1 class='gradient-text'>📊 Interactive Exploratory Data Analysis</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8a99ad;'>Examine relationships, distributions, and loan performance correlation inside the Home Credit database.</p>", unsafe_allow_html=True)
    
    # 5 Business Insights as tabs
    tab_e1, tab_e2, tab_e3, tab_e4, tab_e5 = st.tabs([
        "💰 Income vs Credit", 
        "🎓 Education & Risk", 
        "👴 Age & Default Correlation",
        "📄 Contract Type Affinity",
        "🏢 Employment Experience"
    ])
    
    with tab_e1:
        st.subheader("Business Insight 1: Income vs Requested Credit Size")
        st.write("Repaid loans (Target = 0) vs Defaulted loans (Target = 1). Notice how defaults are concentrated at lower incomes and higher credit amounts (extreme leveraging).")
        
        fig1 = px.scatter(
            raw_df,
            x="AMT_INCOME_TOTAL",
            y="AMT_CREDIT",
            color=raw_df['TARGET'].map({0: 'Repaid', 1: 'Defaulted'}),
            color_discrete_map={'Repaid': '#00ff7f', 'Defaulted': '#ff4d4d'},
            opacity=0.6,
            labels={'color': 'Loan Status', 'AMT_INCOME_TOTAL': 'Income ($)', 'AMT_CREDIT': 'Credit Amount ($)'},
            title="Leverage Map: Credit Size relative to Income"
        )
        fig1.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#ffffff')
        st.plotly_chart(fig1, use_container_width=True)
        
    with tab_e2:
        st.subheader("Business Insight 2: Default Rate by Education Level")
        st.write("Applicants with higher education consistently manifest lower default percentages, supporting education as a major underwriting feature.")
        
        edu_grouped = raw_df.groupby('NAME_EDUCATION_TYPE')['TARGET'].mean().reset_index()
        edu_grouped['TARGET'] = edu_grouped['TARGET'] * 100 # percentage
        edu_grouped = edu_grouped.sort_values('TARGET', ascending=True)
        
        fig2 = px.bar(
            edu_grouped,
            y="NAME_EDUCATION_TYPE",
            x="TARGET",
            orientation="h",
            color="TARGET",
            color_continuous_scale="Reds",
            labels={'NAME_EDUCATION_TYPE': 'Education Level', 'TARGET': 'Default Rate (%)'},
            title="Default Rates across Education Categorizations"
        )
        fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#ffffff')
        st.plotly_chart(fig2, use_container_width=True)
        
    with tab_e3:
        st.subheader("Business Insight 3: Age Distribution & Repayment Behavior")
        st.write("Younger applicants exhibit a significantly higher density of default risk, which flattens out and decreases as applicants age.")
        
        raw_df['AGE_YEARS'] = np.abs(raw_df['DAYS_BIRTH']) / 365.25
        
        fig3 = px.histogram(
            raw_df,
            x="AGE_YEARS",
            color=raw_df['TARGET'].map({0: 'Repaid', 1: 'Defaulted'}),
            color_discrete_map={'Repaid': '#00ff7f', 'Defaulted': '#ff4d4d'},
            barmode="overlay",
            marginal="box",
            labels={'color': 'Status', 'AGE_YEARS': 'Age in Years'},
            title="Applicant Age Density Distribution"
        )
        fig3.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#ffffff')
        st.plotly_chart(fig3, use_container_width=True)
        
    with tab_e4:
        st.subheader("Business Insight 4: Contract Type Default Rates")
        st.write("Compare default rates for Cash Loans vs Revolving Loans.")
        
        ct_grouped = raw_df.groupby('NAME_CONTRACT_TYPE')['TARGET'].mean().reset_index()
        ct_grouped['TARGET'] = ct_grouped['TARGET'] * 100
        
        fig4 = px.bar(
            ct_grouped,
            x="NAME_CONTRACT_TYPE",
            y="TARGET",
            color="NAME_CONTRACT_TYPE",
            color_discrete_sequence=["#00d2ff", "#00ff7f"],
            labels={'NAME_CONTRACT_TYPE': 'Contract Type', 'TARGET': 'Default Rate (%)'},
            title="Default Rates: Cash vs Revolving Loans"
        )
        fig4.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#ffffff')
        st.plotly_chart(fig4, use_container_width=True)
        
    with tab_e5:
        st.subheader("Business Insight 5: Employment Experience impact on Risk")
        st.write("Applicants with longer job tenure manifest solid repayment histories. Retired/unemployed (0 years tenure) have elevated risks.")
        
        raw_df['EMPLOYED_YEARS'] = np.where(
            raw_df['DAYS_EMPLOYED'] >= 365243, 
            0, 
            np.abs(raw_df['DAYS_EMPLOYED']) / 365.25
        )
        
        fig5 = px.box(
            raw_df,
            x="TARGET",
            y="EMPLOYED_YEARS",
            color=raw_df['TARGET'].map({0: 'Repaid', 1: 'Defaulted'}),
            color_discrete_map={'Repaid': '#00ff7f', 'Defaulted': '#ff4d4d'},
            labels={'TARGET': 'Default (0=No, 1=Yes)', 'EMPLOYED_YEARS': 'Employment Experience (Years)'},
            title="Job Tenure Spread vs Credit Outcome"
        )
        fig5.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#ffffff')
        st.plotly_chart(fig5, use_container_width=True)

# ================= RISK ASSESSOR VIEW =================
elif choice == "🔍 Applicant Risk Assessor":
    st.markdown("<h1 class='gradient-text'>🔍 Automated Applicant Risk Assessor</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8a99ad;'>Enter new applicant parameters, obtain live ML model scoring, explainability factors, and automated policy decisioning.</p>", unsafe_allow_html=True)
    
    st.write("---")
    
    # Form layout
    with st.form("risk_assessor_form"):
        col_f1, col_f2, col_f3 = st.columns(3)
        
        with col_f1:
            st.subheader("Personal & Demographic")
            gender = st.selectbox("CODE_GENDER", preprocessor.cat_mappings['CODE_GENDER'])
            education = st.selectbox("NAME_EDUCATION_TYPE", preprocessor.cat_mappings['NAME_EDUCATION_TYPE'])
            family_status = st.selectbox("NAME_FAMILY_STATUS", preprocessor.cat_mappings['NAME_FAMILY_STATUS'])
            housing_type = st.selectbox("NAME_HOUSING_TYPE", preprocessor.cat_mappings['NAME_HOUSING_TYPE'])
            age_y = st.slider("Age (Years)", 21, 75, 38)
            days_birth = -int(age_y * 365.25)
            
        with col_f2:
            st.subheader("Financial Profile")
            contract_type = st.selectbox("NAME_CONTRACT_TYPE", preprocessor.cat_mappings['NAME_CONTRACT_TYPE'])
            suite_type = st.selectbox("NAME_TYPE_SUITE", preprocessor.cat_mappings['NAME_TYPE_SUITE'])
            income_type = st.selectbox("NAME_INCOME_TYPE", preprocessor.cat_mappings['NAME_INCOME_TYPE'])
            
            income = st.number_input("Annual Income ($)", min_value=10000, max_value=1000000, value=75000, step=5000)
            credit = st.number_input("Requested Credit Size ($)", min_value=20000, max_value=2000000, value=250000, step=10000)
            annuity = st.number_input("Annuity Amount ($)", min_value=1000, max_value=150000, value=12500, step=500)
            goods_price = credit * 0.95 # derived
            
            own_car = st.selectbox("FLAG_OWN_CAR", preprocessor.cat_mappings['FLAG_OWN_CAR'])
            own_realty = st.selectbox("FLAG_OWN_REALTY", preprocessor.cat_mappings['FLAG_OWN_REALTY'])
            
            if own_car == 'Y':
                car_age = st.number_input("Car Age (Years)", 0, 40, 5)
            else:
                car_age = np.nan
                
            children = st.number_input("Number of Children", 0, 8, 1)
            
            # Employment history
            is_pensioner = (income_type == 'Pensioner')
            if is_pensioner:
                days_employed = 365243
            else:
                work_exp_y = st.slider("Employment Tenure (Years)", 0.0, 45.0, 5.0)
                days_employed = -int(work_exp_y * 365.25)
                
        with col_f3:
            st.subheader("External Trust Scores")
            st.write("Calculated credit rating scores from third-party credit bureaus (higher is better).")
            ext_1 = st.slider("External Source 1 Score", 0.0, 1.0, 0.52)
            ext_2 = st.slider("External Source 2 Score", 0.0, 1.0, 0.48)
            ext_3 = st.slider("External Source 3 Score", 0.0, 1.0, 0.45)
            
        submit_btn = st.form_submit_button("Evaluate Applicant Risk", use_container_width=True)
        
    if submit_btn:
        # Assemble dictionary
        applicant = {
            'NAME_CONTRACT_TYPE': contract_type,
            'CODE_GENDER': gender,
            'FLAG_OWN_CAR': own_car,
            'FLAG_OWN_REALTY': own_realty,
            'CNT_CHILDREN': children,
            'AMT_INCOME_TOTAL': income,
            'AMT_CREDIT': credit,
            'AMT_ANNUITY': annuity,
            'AMT_GOODS_PRICE': goods_price,
            'NAME_TYPE_SUITE': suite_type,
            'NAME_INCOME_TYPE': income_type,
            'NAME_EDUCATION_TYPE': education,
            'NAME_FAMILY_STATUS': family_status,
            'NAME_HOUSING_TYPE': housing_type,
            'DAYS_BIRTH': days_birth,
            'DAYS_EMPLOYED': days_employed,
            'OWN_CAR_AGE': car_age,
            'EXT_SOURCE_1': ext_1,
            'EXT_SOURCE_2': ext_2,
            'EXT_SOURCE_3': ext_3
        }
        
        # 1. Run ML Scoring
        scoring_res = score_applicant(applicant)
        
        # 2. Run Policy Rules
        rules_res = rules_engine.evaluate(applicant, scoring_res)
        
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        
        st.header("Evaluation Results Summary")
        
        col_res1, col_res2 = st.columns([1, 1])
        
        with col_res1:
            decision = rules_res['decision']
            summary_txt = rules_res['summary']
            score = scoring_res['risk_score']
            band = scoring_res['risk_band']
            
            # Map decsision to color card
            if decision == "APPROVED":
                color_hex = "#00ff7f"
                icon = "✅"
            elif decision == "MANUAL_REVIEW":
                color_hex = "#ffd700"
                icon = "⚠️"
            else:
                color_hex = "#ff4d4d"
                icon = "❌"
                
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.06); border-radius:12px; padding:25px; box-shadow:0 8px 32px rgba(0,0,0,0.3);">
                <h3 style="margin-top:0px; color:#8a99ad;">Auto-Decision</h3>
                <div style="font-size:2.2rem; font-weight:800; color:{color_hex}; margin-bottom:12px;">{icon} {decision}</div>
                <p style="font-size:1.1rem; color:#ffffff; line-height:1.5;">{summary_txt}</p>
                <hr style="opacity:0.1; margin:15px 0;" />
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <div style="font-size:0.85rem; color:#8a99ad; text-transform:uppercase;">ML Risk Score</div>
                        <div style="font-size:2rem; font-weight:700; color:#ffffff;">{score} <span style="font-size:1rem; font-weight:400; color:#8a99ad;">/ 100</span></div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:0.85rem; color:#8a99ad; text-transform:uppercase;">ML Risk Band</div>
                        <div style="font-size:1.5rem; font-weight:700; color:{color_hex};">{band}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Triggered rules list
            st.markdown("<br/>", unsafe_allow_html=True)
            st.subheader("Policy Engine Compliance Review")
            triggered = rules_res['triggered_rules']
            if not triggered:
                st.success("Clean Application. 0 credit policy violations triggered.")
            else:
                for t_rule in triggered:
                    sev = t_rule['severity']
                    desc = t_rule['description']
                    if sev == 'CRITICAL':
                        st.error(f"🛑 **{t_rule['rule']}** (Hard Policy Reject)  \n*{desc}*")
                    else:
                        st.warning(f"⚠️ **{t_rule['rule']}** (Manual Underwrite Refer)  \n*{desc}*")
                        
        with col_res2:
            st.subheader("Explainable AI (SHAP) Model Drivers")
            st.write("This interactive chart details exactly how individual applicant inputs influenced the model probability. Red bars indicate features raising credit default risk, while Green bars represent mitigating features reducing credit risk.")
            
            exps = scoring_res['explanations']
            
            if not exps:
                st.warning("No significant model driver contributions could be computed.")
            else:
                # Convert list of dicts to dataframe for plotting
                df_exp = pd.DataFrame(exps)
                
                # Assign colors
                df_exp['Color'] = np.where(df_exp['contribution'] > 0, 'Risk Raiser (Default)', 'Risk Mitigator (Repay)')
                
                # Plot horizontal bar chart
                fig_exp = px.bar(
                    df_exp,
                    x='contribution',
                    y='display_name',
                    color='Color',
                    orientation='h',
                    color_discrete_map={'Risk Raiser (Default)': '#ff4d4d', 'Risk Mitigator (Repay)': '#00ff7f'},
                    labels={'contribution': 'Risk Weight Factor (SHAP)', 'display_name': 'Applicant Feature'},
                    title="Top Model Predictor Contributions"
                )
                fig_exp.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font_color='#ffffff',
                    legend_title_text='Effect Direction'
                )
                st.plotly_chart(fig_exp, use_container_width=True)

# ================= BUSINESS RULES ENGINE =================
elif choice == "📋 Business Rules Engine":
    st.markdown("<h1 class='gradient-text'>📋 Business Rules Engine & Credit Policies</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8a99ad;'>Automated credit underwriting policy guidelines, threshold triggers, and regulatory compliance standards.</p>", unsafe_allow_html=True)
    
    st.write("---")
    
    st.write("""
    Banks and financial lenders combine Machine Learning scores with hard-coded business rules to satisfy credit risk appetite, regulatory standards, and credit compliance.
    Below are the active credit policy rules running inside our **Rules Engine Module** (`src/ml/rules.py`):
    """)
    
    policies = rules_engine.get_policy_summary()
    st.table(policies)
    
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.subheader("Rules Engine Rationale & Auditing")
    st.info("""
    💡 **Auditing Compliance Note**:  
    Underwriting decisions require explainability by design. If a rule triggers a **Hard Reject** (e.g., Debt-to-Income exceeding 8.0x), the application is immediately declined, bypasses the ML classifier, and records the exact rule name to satisfy **Fair Lending and Adverse Action** notification guidelines.
    """)

# ================= CHATBOT VIEW =================
elif choice == "💬 Talk-to-Data Chatbot":
    st.markdown("<h1 class='gradient-text'>💬 Conversational Talk-to-Data Assistant</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8a99ad;'>Ask natural language questions about the credit risk applicants database, and see them translated to SQL queries with live database results.</p>", unsafe_allow_html=True)
    
    # Clickable Suggestion Buttons
    st.markdown("### 💡 Sample Inquiries")
    st.write("Click any sample query to copy and execute it against the SQLite engine:")
    
    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        if st.button("What is the average credit amount of clients who defaulted?"):
            st.session_state.chat_query = "What is the average credit amount of clients who defaulted?"
    with col_s2:
        if st.button("Show me the top 5 highest income applicants"):
            st.session_state.chat_query = "Show me the top 5 highest income applicants"
    with col_s3:
        if st.button("How many cash loans are there vs revolving loans?"):
            st.session_state.chat_query = "How many cash loans are there vs revolving loans?"
            
    col_s4, col_s5, col_s6 = st.columns(3)
    with col_s4:
        if st.button("What is the default rate of married applicants?"):
            st.session_state.chat_query = "What is the default rate of married applicants?"
    with col_s5:
        if st.button("What is the average age of applicants?"):
            st.session_state.chat_query = "What is the average age of applicants?"
    with col_s6:
        if st.button("How many applicants are pensioners?"):
            st.session_state.chat_query = "How many applicants are pensioners?"
            
    st.markdown("<hr style='opacity:0.1; margin:20px 0;' />", unsafe_allow_html=True)
    
    # Initialize message history
    if "messages" not in st.session_state:
        st.session_state.messages = []
        
    # Display message history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sql" in message and message["role"] == "assistant":
                with st.expander("Executed SQL Command"):
                    st.code(message["sql"], language="sql")
                if "df" in message and not message["df"].empty:
                    with st.expander("Raw SQL Result"):
                        st.dataframe(message["df"])
                        
    # Chat Input handler (handles clicked samples as well)
    user_input = st.chat_input("Ask about the applicant database...")
    
    # If a button was clicked, load it as query
    query_to_run = user_input
    if "chat_query" in st.session_state and st.session_state.chat_query:
        query_to_run = st.session_state.chat_query
        st.session_state.chat_query = None # clear
        
    if query_to_run:
        # Display user message
        with st.chat_message("user"):
            st.markdown(query_to_run)
            
        st.session_state.messages.append({"role": "user", "content": query_to_run})
        
        # Execute chat pipeline
        with st.spinner("Translating natural language, querying SQLite, compiling narrative..."):
            res = chatbot.chat(query_to_run)
            
        with st.chat_message("assistant"):
            st.markdown(res['narrative'])
            
            if res['success']:
                with st.expander("Executed SQL Command"):
                    st.code(res['sql_query'], language="sql")
                if not res['results_df'].empty:
                    with st.expander("Raw SQL Result"):
                        st.dataframe(res['results_df'])
                        
        st.session_state.messages.append({
            "role": "assistant",
            "content": res['narrative'],
            "sql": res['sql_query'],
            "df": res['results_df']
        })
