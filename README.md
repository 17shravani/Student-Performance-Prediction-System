# EduNova AI - Student Performance Prediction System 🎓🤖

An industry-grade, multi-agent AI ecosystem designed to predict student performance, evaluate dropout risks, and generate actionable academic interventions.

## 🚀 The Problem & Solution
**Problem:** Educational institutions and EdTech platforms struggle to proactively identify at-risk students before they fail or drop out. Traditional rule-based alerts are slow and lack holistic understanding of a student's engagement.
**Solution:** EduNova AI uses a calibrated Machine Learning pipeline (XGBoost) combined with an intelligent rules-engine Copilot to analyze academic history, behavioral engagement, and demographics in real-time, delivering risk probabilities and targeted intervention strategies directly to advisors.

## 🛠 Tech Stack
- **Frontend / UI:** Streamlit (Customized Premium Next.js-inspired UI)
- **Backend API:** FastAPI
- **Machine Learning:** XGBoost Classifier, Scikit-learn, Isotonic Probability Calibration
- **Data Engineering:** Pandas, Numpy (Synthetic Data Generator)
- **Visualization:** Plotly

## 🧠 System Architecture (Multi-Agent Design)
1. **Decision Agent (ML Model):** An XGBoost Classifier trained on student data, wrapped in an Isotonic Calibration layer for highly accurate probability distributions.
2. **Recommendation Agent (Rules Engine):** A logic-driven agent that translates model probabilities and feature combinations into plain-English "Interventions" for advisors.
3. **Communication Agent (API):** A robust FastAPI backend exposing `/predict` and `/explain` endpoints.

```text
Student Data ──► FastAPI (Backend) ──► XGBoost Model (Decision Agent)
                                          │
                                          ▼
Streamlit UI ◄── AI Explanations ◄── Rules Engine (Recommendation Agent)
(Adviser View)   & Interventions
```

## 📂 Project Structure
```text
ML-Student Performance Prediction System/
│
├── data/                  # Generated synthetic dataset (students.csv)
├── models/                # Saved trained XGBoost model and schema
├── src/
│   ├── generate_data.py   # Synthetic data generation engine
│   └── train.py           # ML Pipeline training and calibration script
├── serving/
│   └── app.py             # FastAPI backend microservice
├── ui/
│   └── dashboard.py       # Premium Streamlit UI application
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation
```

## ⚙️ Installation & Usage

**1. Clone or Download Repository**
Navigate to the project directory in your terminal.

**2. Install Dependencies**
```bash
pip install -r requirements.txt
```

**3. Generate Data & Train Model**
*(Required only for the first run or if you modify the dataset)*
```bash
python src/generate_data.py
python src/train.py
```

**4. Start the Backend API (FastAPI)**
Run the serving layer in a new terminal window:
```bash
uvicorn serving.app:app --reload --port 8000
```
*(The API will be available at http://localhost:8000/docs)*

**5. Start the Frontend Dashboard (Streamlit)**
Run the UI in a separate terminal window:
```bash
streamlit run ui/dashboard.py
```
*(The dashboard will open automatically in your browser)*

## 💼 Business & Startup Viability
- **B2B SaaS Potential:** Universities can license this predictive model via API to integrate directly into their native LMS (Canvas, Blackboard).
- **Scalability:** The decoupled architecture (FastAPI + UI) allows the ML processing to scale horizontally on cloud infrastructure (AWS/GCP) via Docker containers.
- **ROI:** By increasing student retention by just 2%, universities can save millions in lost tuition revenue, making the software pay for itself.

## 👨‍💻 Author
**Shravani1712** - Data Scientist & AI Engineer
Building scalable machine learning solutions for real-world impact.
