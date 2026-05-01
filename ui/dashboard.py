import streamlit as st
import requests
import json
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="EduNova AI - Next.js Inspired Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium UI CSS mimicking a Next.js / Tailwind aesthetic
st.markdown("""
<style>
    /* Global Styles */
    body {
        font-family: 'Inter', sans-serif;
        background-color: #0f172a;
        color: #f8fafc;
    }
    
    /* Hide Streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Custom Styling */
    .stApp {
        background-color: #0f172a;
    }
    
    .stSidebar {
        background-color: #1e293b;
        border-right: 1px solid #334155;
    }
    
    /* Metric Cards */
    div[data-testid="metric-container"] {
        background: linear-gradient(145deg, #1e293b, #0f172a);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    div[data-testid="metric-container"] > div {
        color: #f8fafc !important;
    }
    div[data-testid="metric-container"] label {
        color: #94a3b8 !important;
        font-weight: 500;
        text-transform: uppercase;
        font-size: 0.75rem;
    }
    
    /* Title Styling */
    h1, h2, h3 {
        color: #f8fafc !important;
        font-weight: 700;
        letter-spacing: -0.025em;
    }
    
    .gradient-text {
        background: linear-gradient(to right, #3b82f6, #8b5cf6, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    
    /* Cards and Containers */
    .dashboard-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease-in-out;
    }
    .dashboard-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
    }
    
    /* Interventions Styling */
    .intervention-item {
        background: rgba(239, 68, 68, 0.1);
        border-left: 4px solid #ef4444;
        padding: 1rem;
        margin-bottom: 0.5rem;
        border-radius: 4px;
        color: #f8fafc;
    }
    .intervention-title {
        font-weight: 600;
        color: #fca5a5;
    }
    .strength-item {
        background: rgba(34, 197, 94, 0.1);
        border-left: 4px solid #22c55e;
        padding: 1rem;
        margin-bottom: 0.5rem;
        border-radius: 4px;
        color: #f8fafc;
    }
</style>
""", unsafe_allow_html=True)

# API Endpoint Configuration
API_URL = "http://localhost:8085"

st.markdown('<h1 class="gradient-text">EduNova AI Copilot</h1>', unsafe_allow_html=True)
st.markdown("### 🎯 Predictive Student Success & Intervention Platform")
st.markdown("---")

# Sidebar for Input Features
with st.sidebar:
    st.header("⚙️ Simulation Settings")
    st.info("Adjust the parameters to simulate a student profile and analyze risk.")
    
    # Pre-filled persona selection
    persona = st.selectbox("Select Profile Persona", ["Average Student", "At-Risk (Low Attendance)", "At-Risk (Low Academics)", "High Achiever"])
    
    # Logic to map persona to default values
    defs = {
        "Average Student": {"gpa": 2.8, "att": 75.0, "study": 15.0, "quiz": 70.0, "assign": 75.0, "midterm": 70.0, "lms": 5.0},
        "At-Risk (Low Attendance)": {"gpa": 3.0, "att": 45.0, "study": 10.0, "quiz": 65.0, "assign": 60.0, "midterm": 70.0, "lms": 2.0},
        "At-Risk (Low Academics)": {"gpa": 2.0, "att": 85.0, "study": 12.0, "quiz": 40.0, "assign": 45.0, "midterm": 35.0, "lms": 4.0},
        "High Achiever": {"gpa": 3.8, "att": 95.0, "study": 25.0, "quiz": 92.0, "assign": 95.0, "midterm": 90.0, "lms": 12.0}
    }
    
    d = defs[persona]
    
    st.subheader("Academic History")
    prior_gpa = st.slider("Prior GPA", 1.0, 4.0, d['gpa'], 0.1)
    
    st.subheader("Engagement & Behavior")
    attendance_pct = st.slider("Attendance %", 0.0, 100.0, d['att'], 1.0)
    study_hours_wk = st.slider("Study Hours / Week", 0.0, 40.0, d['study'], 1.0)
    lms_logins_wk = st.slider("LMS Logins / Week", 0.0, 30.0, d['lms'], 1.0)
    on_time_submit_pct = st.slider("On-Time Submissions %", 0.0, 100.0, (d['att'] + d['study'])/2, 1.0)
    forum_posts = st.number_input("Forum Posts", 0, 100, int(d['lms']*1.5))
    
    st.subheader("Current Performance")
    quiz_avg = st.slider("Quiz Average %", 0.0, 100.0, d['quiz'], 1.0)
    assign_avg = st.slider("Assignment Average %", 0.0, 100.0, d['assign'], 1.0)
    midterm = st.slider("Midterm Score %", 0.0, 100.0, d['midterm'], 1.0)
    
    st.subheader("Demographics")
    gender = st.selectbox("Gender", ["F", "M", "Other"])
    school_type = st.selectbox("School Type", ["Public", "Private", "Charter"])
    parent_edu = st.selectbox("Parent Education", ["High School", "Bachelors", "Masters", "PhD"])
    commute_min = st.number_input("Commute Minutes", 0, 120, 30)
    
    analyze_btn = st.button("🚀 Run AI Analysis", use_container_width=True, type="primary")

# Main content area
col1, col2 = st.columns([2, 3])

if analyze_btn:
    payload = {
        "prior_gpa": prior_gpa,
        "attendance_pct": attendance_pct,
        "study_hours_wk": study_hours_wk,
        "quiz_avg": quiz_avg,
        "assign_avg": assign_avg,
        "midterm": midterm,
        "on_time_submit_pct": on_time_submit_pct,
        "lms_logins_wk": lms_logins_wk,
        "forum_posts": forum_posts,
        "commute_min": float(commute_min),
        "gender": gender,
        "school_type": school_type,
        "parent_edu": parent_edu
    }
    
    try:
        with st.spinner("Analyzing student profile..."):
            pred_response = requests.post(f"{API_URL}/predict", json=payload)
            expl_response = requests.post(f"{API_URL}/explain", json=payload)
            
            if pred_response.status_code == 200 and expl_response.status_code == 200:
                pred_data = pred_response.json()['prediction']
                expl_data = expl_response.json()['analysis']
                
                with col1:
                    st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
                    st.subheader("📊 Risk Assessment")
                    
                    risk_prob = pred_data['risk_probability'] * 100
                    pass_prob = pred_data['pass_probability'] * 100
                    is_at_risk = pred_data['is_at_risk']
                    risk_level = pred_data['risk_level']
                    
                    # Risk Gauge Chart
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = risk_prob,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Dropout Risk Score", 'font': {'color': '#f8fafc', 'size': 20}},
                        number = {'suffix': "%", 'font': {'color': '#f8fafc'}},
                        gauge = {
                            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
                            'bar': {'color': "#3b82f6" if not is_at_risk else "#ef4444"},
                            'bgcolor': "rgba(0,0,0,0)",
                            'borderwidth': 2,
                            'bordercolor': "#334155",
                            'steps': [
                                {'range': [0, 20], 'color': 'rgba(34, 197, 94, 0.3)'},
                                {'range': [20, 50], 'color': 'rgba(234, 179, 8, 0.3)'},
                                {'range': [50, 80], 'color': 'rgba(249, 115, 22, 0.3)'},
                                {'range': [80, 100], 'color': 'rgba(239, 68, 68, 0.3)'}
                            ]
                        }
                    ))
                    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="rgba(0,0,0,0)", font={'color': "#f8fafc"})
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Metrics
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Risk Level", risk_level, delta="- Critical" if risk_level == "Critical" else "")
                    m2.metric("Pass Prob.", f"{pass_prob:.1f}%")
                    m3.metric("Status", "⚠️ Intervention Required" if is_at_risk else "✅ On Track")
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                with col2:
                    st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
                    st.subheader("🧠 Multi-Agent Copilot Insights")
                    
                    st.markdown("##### 🚨 Active Warnings & Interventions")
                    if expl_data['warnings']:
                        for w in expl_data['warnings']:
                            st.markdown(f"""
                            <div class="intervention-item">
                                <span class="intervention-title">[{w['factor']}]</span> {w['message']}<br/>
                                <strong>Suggested Action:</strong> {w['intervention']}
                            </div>
                            """, unsafe_allow_html=True)
                    else:
                        st.success("No active warnings for this student profile.")
                        
                    st.markdown("##### 🌟 Profile Strengths")
                    if expl_data['strengths']:
                        for s in expl_data['strengths']:
                            st.markdown(f"""
                            <div class="strength-item">
                                <span style="color:#86efac; font-weight:bold;">[{s['factor']}]</span> {s['message']}
                            </div>
                            """, unsafe_allow_html=True)
                    else:
                        st.warning("No notable strengths identified.")
                        
                    st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.error("Error communicating with the backend API.")
    except requests.exceptions.ConnectionError:
        st.error("Failed to connect to the FastAPI backend. Ensure the server is running on localhost:8000.")
else:
    # Default landing state
    st.markdown("""
    <div style="text-align: center; padding: 4rem; background-color: #1e293b; border-radius: 12px; border: 1px dashed #475569;">
        <h2>Welcome to the Next.js/FastAPI Ecosystem Simulation</h2>
        <p style="color: #94a3b8; font-size: 1.1rem; max-width: 600px; margin: 0 auto;">
            This interactive dashboard acts as the 'Adviser View'. Use the sidebar to configure a student's profile, and the AI will predict their end-term performance risk using our calibrated XGBoost model and rule-based Expert Agent.
        </p>
        <br/>
        <p style="color: #64748b;">👈 Adjust parameters in the sidebar and click <b>Run AI Analysis</b> to begin.</p>
    </div>
    """, unsafe_allow_html=True)
