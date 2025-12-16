import streamlit as st
import requests
import pandas as pd
import base64

BACKEND_URL = "http://localhost:8000"

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Data Analyst",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- CUSTOM CSS (MODERN + VIBRANT) ----------------
st.markdown("""
<style>
    /* Global */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #e4edf9 100%);
        padding: 20px;
    }
    body {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }

    /* Header Gradient */
    .gradient-header {
        background: linear-gradient(90deg, #4f46e5, #7c3aed, #ec4899);
        padding: 30px 20px;
        border-radius: 20px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 30px rgba(124, 58, 237, 0.3);
        margin-bottom: 30px;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .gradient-header:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 35px rgba(124, 58, 237, 0.45);
    }

    /* Metrics & Cards */
    .metric-box {
        background: white;
        padding: 20px;
        border-radius: 16px;
        box-shadow: 0 6px 20px rgba(0,0,0,0.08);
        text-align: center;
        transition: all 0.3s ease;
        border: 1px solid #eaeaef;
    }
    .metric-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 25px rgba(0,0,0,0.12);
        border-color: #c7d2fe;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #4f46e5, #7c3aed);
        color: white;
        border: none;
        padding: 12px 24px;
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.4);
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #4338ca, #6d28d9);
        transform: scale(1.03);
        box-shadow: 0 6px 20px rgba(124, 58, 237, 0.6);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f4ff !important;
        border-radius: 12px 12px 0 0;
        color: #4f46e5 !important;
        font-weight: 600;
        border: none !important;
        box-shadow: none !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #4f46e5, #7c3aed) !important;
        color: white !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        font-weight: 600 !important;
        background-color: #f0f4ff !important;
        border-radius: 10px !important;
        padding: 10px !important;
    }

    /* Dataframe */
    .dataframe {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid #e2e8f0;
    }

    /* Small Text */
    .small-text {
        color: #718096;
        font-size: 13px;
    }

    /* Divider */
    hr {
        border-top: 2px solid #e2e8f0;
        margin: 2rem 0;
    }

    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .fade-in {
        animation: fadeIn 0.6s ease forwards;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- SESSION STATE ----------------
if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False
if "result" not in st.session_state:
    st.session_state.result = None

# ---------------- HEADER ----------------
st.markdown("""
<div class="gradient-header fade-in">
    <h1>🎯 AI Data Analyst Pro</h1>
    <p>Upload CSV • Ask Natural Questions • Get AI-Powered Insights & Visuals</p>
</div>
""", unsafe_allow_html=True)

# ---------------- FILE UPLOAD ----------------
st.subheader("📁 Step 1: Upload Your Dataset")

uploaded_file = st.file_uploader(
    "Drag & drop your CSV file here",
    type=["csv"],
    help="Supports UTF-8 and Latin-1 encoded CSV files"
)

if uploaded_file:
    try:
        df_preview = pd.read_csv(uploaded_file, nrows=5, encoding="utf-8")
    except:
        df_preview = pd.read_csv(uploaded_file, nrows=5, encoding="latin-1")

    st.success("✅ File uploaded successfully!")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="metric-box"><h3>📋 Preview Rows</h3><h2>{}</h2></div>'.format(df_preview.shape[0]), unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-box"><h3>🗂 Columns</h3><h2>{}</h2></div>'.format(df_preview.shape[1]), unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-box"><h3>📏 File Size</h3><h2>{} KB</h2></div>'.format(round(uploaded_file.size / 1024, 2)), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.dataframe(df_preview, use_container_width=True, height=200)

# ---------------- QUERY ----------------
if uploaded_file:
    st.subheader("💬 Step 2: Ask Your Question")

    query = st.text_area(
        "Ask in plain English — e.g., 'What caused the drop in sales in Q3?'",
        placeholder="Why did user engagement decline last month?",
        height=80,
        help="Be specific for better insights!"
    )

    col1, col2 = st.columns([1, 5])
    with col2:
        run_btn = st.button("🚀 Run AI Analysis", use_container_width=True)

    if run_btn:
        if not query.strip():
            st.error("⚠️ Please enter a meaningful question.")
        else:
            with st.spinner("🤖 AI is analyzing your data... This may take 10–30 seconds."):
                files = {
                    "file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")
                }
                data = {"user_query": query}

                try:
                    response = requests.post(
                        f"{BACKEND_URL}/api/v1/analyze/",
                        files=files,
                        data=data,
                        timeout=60
                    )

                    if response.status_code == 200:
                        st.session_state.result = response.json()
                        st.session_state.analysis_done = True
                    else:
                        st.error(f"❌ Analysis failed (Error {response.status_code})")
                except Exception as e:
                    st.error(f"⚠️ Connection error: {str(e)}")

# ---------------- RESULTS ----------------
if st.session_state.analysis_done:
    result = st.session_state.result

    st.divider()
    st.subheader("✨ AI-Powered Insights Dashboard")

    # -------- KPIs --------
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("📊 Data Quality", f"{int(result.get('data_quality_score', 0)*100)}%")
    k2.metric("🔢 Total Rows", result.get("total_rows", "N/A"))
    k3.metric("🗂 Columns", result.get("total_columns", "N/A"))
    k4.metric("⚠️ Missing Cells", result.get("missing_count", "N/A"))

    # -------- TABS --------
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📈 Overview", "🎯 Key Insights", "🖼 Smart Visuals", "📄 Full Report"]
    )

    # -------- OVERVIEW --------
    with tab1:
        st.info("🧠 Contextual summary generated by AI based on your dataset and question.")
        st.markdown(f"**Your Question:** *{query}*")
        summary = result.get("summary", "No overview generated.")
        st.write(summary)

    # -------- INSIGHTS --------
    with tab2:
        insights = result.get("insights", [])
        if insights:
            for i, insight in enumerate(insights, 1): 
                print("insights:",insight)
                title = insight.get('title', f'Insight {i}')
                with st.expander(f"💡 {title}"):
                    if insight.get("what"):
                        st.markdown(f"**What happened?** {insight['what']}")
                    if insight.get("why"):
                        st.markdown(f"**Why it happened?** {insight['why']}")
                    if insight.get("impact"):
                        st.markdown(f"**Business Impact:** {insight['impact']}")
                    if insight.get("action"):
                        st.markdown(f"**Recommended Action:** {insight['action']}")
        else:
            st.warning("No actionable insights generated. Try rephrasing your question.")

    # -------- VISUALS --------
    with tab3:
        st.subheader("🎨 AI-Generated Visualizations")
        visuals = result.get("visualizations", [])
        if visuals:
            for i in range(0, len(visuals), 2):
                cols = st.columns(2)
                for j, idx in enumerate([i, i+1]):
                    if idx < len(visuals):
                        with cols[j]:
                            try:
                                image_bytes = base64.b64decode(visuals[idx])
                                st.image(image_bytes, use_column_width=True, caption=f"Figure {idx+1}")
                            except Exception as e:
                                st.error(f"Failed to load image {idx+1}")
        else:
            st.info("No visualizations generated.")

    # -------- REPORT --------

    with tab4:
        st.subheader("📥 Download Full Report")
        st.write("Get a complete HTML report with all insights, charts, and recommendations.")

        if st.button("⬇️ Generate & Download Report", key="download_btn"):
            try:
                r = requests.get(f"{BACKEND_URL}/api/v1/analyze/report", timeout=30)
                if r.status_code == 200:
                    st.download_button(
                        label="✅ Click to Download Full Report",
                        data=r.content,
                        file_name="AI_Data_Analyst_Report.html",
                        mime="text/html",
                        key="download_report"
                    )
                else:
                    st.error("❌ Failed to generate report. Please try again.")
            except Exception as e:
                st.error(f"⚠️ Error: {str(e)}")

    # -------- RESET BUTTON --------
    st.divider()
    col_center = st.columns([1, 2, 1])
    with col_center[1]:
        if st.button("🔄 Analyze Another Dataset", use_container_width=True):
            st.session_state.clear()
            st.experimental_rerun()