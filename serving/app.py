from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import numpy as np
import os

app = FastAPI(
    title="EduNova AI - Student Intelligence Service",
    description="Predictive model API for student performance and risk alerts.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for caching model
MODEL = None
FEATURE_SCHEMA = None

def load_model():
    global MODEL, FEATURE_SCHEMA
    if MODEL is None:
        try:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(base_dir, '..', 'models', 'student_risk_model.joblib')
            schema_path = os.path.join(base_dir, '..', 'models', 'feature_schema.joblib')
            
            MODEL = joblib.load(model_path)
            FEATURE_SCHEMA = joblib.load(schema_path)
            print("Model and schema loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")

class StudentFeatures(BaseModel):
    prior_gpa: float = Field(..., ge=0.0, le=4.0)
    attendance_pct: float = Field(..., ge=0.0, le=100.0)
    study_hours_wk: float = Field(..., ge=0.0, le=168.0)
    quiz_avg: float = Field(..., ge=0.0, le=100.0)
    assign_avg: float = Field(..., ge=0.0, le=100.0)
    midterm: float = Field(..., ge=0.0, le=100.0)
    on_time_submit_pct: float = Field(..., ge=0.0, le=100.0)
    lms_logins_wk: float = Field(..., ge=0.0)
    forum_posts: int = Field(..., ge=0)
    commute_min: float = Field(..., ge=0.0)
    gender: str
    school_type: str
    parent_edu: str

@app.on_event("startup")
def startup_event():
    load_model()

@app.get("/")
def root():
    return {"status": "online", "service": "EduNova AI API"}

@app.post("/predict")
def predict_student_risk(features: StudentFeatures):
    if MODEL is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Ensure training script has run.")
        
    try:
        # Convert to DataFrame
        data = pd.DataFrame([features.dict()])
        
        # Predict probability
        proba = MODEL.predict_proba(data)[0]
        pass_prob = float(proba[1]) # Probability of passing
        risk_prob = float(proba[0]) # Probability of failing (risk)
        
        is_at_risk = bool(risk_prob > 0.5)
        
        # Determine risk level
        if risk_prob > 0.8:
            risk_level = "Critical"
        elif risk_prob > 0.5:
            risk_level = "High"
        elif risk_prob > 0.2:
            risk_level = "Moderate"
        else:
            risk_level = "Low"
            
        return {
            "prediction": {
                "pass_probability": round(pass_prob, 4),
                "risk_probability": round(risk_prob, 4),
                "is_at_risk": is_at_risk,
                "risk_level": risk_level
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/explain")
def explain_risk(features: StudentFeatures):
    """Provides a lightweight, rule-based explanation for risk factors."""
    # This simulates the RecommendationAgent logic
    data = features.dict()
    
    warnings = []
    strengths = []
    
    if data['attendance_pct'] < 75:
        warnings.append({"factor": "Attendance", "message": "Attendance is critically low.", "intervention": "Schedule mandatory advisor check-in."})
    else:
        strengths.append({"factor": "Attendance", "message": "Good attendance rate."})
        
    if data['study_hours_wk'] < 10:
        warnings.append({"factor": "Study Hours", "message": "Low self-study hours reported.", "intervention": "Recommend study groups or tutoring."})
    
    if (data['quiz_avg'] + data['assign_avg'])/2 < 60:
        warnings.append({"factor": "Formative Assessments", "message": "Struggling with quizzes and assignments.", "intervention": "Assign review modules and TA sessions."})
        
    if data['lms_logins_wk'] < 3:
        warnings.append({"factor": "Engagement", "message": "Low interaction with the Learning Management System.", "intervention": "Send automated nudges and deadline reminders."})
        
    if data['prior_gpa'] < 2.5:
         warnings.append({"factor": "Academic History", "message": "Historical GPA indicates need for extended support.", "intervention": "Enroll in early academic coaching."})
         
    return {
        "analysis": {
            "warnings": warnings,
            "strengths": strengths,
            "recommended_action_plan": [w['intervention'] for w in warnings] if warnings else ["Continue current track. No immediate intervention needed."]
        }
    }
