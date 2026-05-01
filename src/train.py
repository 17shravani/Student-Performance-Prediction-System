import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

def train_model():
    print("Loading data...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, '..', 'data', 'students.csv')
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}. Run generate_data.py first.")
        return
        
    df = pd.read_csv(data_path)
    
    # Define features and target
    # Exclude leaky features: final_score, final_grade_band
    # Exclude ID
    target = 'passed'
    features_to_drop = ['student_id', 'final_score', 'final_grade_band', target]
    
    X = df.drop(columns=features_to_drop)
    y = df[target]
    
    # Identify numeric and categorical columns
    numeric_features = ['prior_gpa', 'attendance_pct', 'study_hours_wk', 'quiz_avg', 
                       'assign_avg', 'midterm', 'on_time_submit_pct', 'lms_logins_wk', 
                       'forum_posts', 'commute_min']
    categorical_features = ['gender', 'school_type', 'parent_edu']
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Building preprocessing pipeline...")
    # Preprocessing for numerical data
    numeric_transformer = StandardScaler()

    # Preprocessing for categorical data
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

    # Bundle preprocessing for numerical and categorical data
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    print("Defining model architecture...")
    # Define model (XGBoost)
    xgb_model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )

    # Create full pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', xgb_model)
    ])
    
    print("Calibrating probabilities...")
    # Calibrate probabilities for reliable risk scoring
    calibrated_pipeline = CalibratedClassifierCV(pipeline, method='isotonic', cv=3)
    calibrated_pipeline.fit(X_train, y_train)
    
    print("Evaluating model...")
    # Predict
    y_pred = calibrated_pipeline.predict(X_test)
    y_proba = calibrated_pipeline.predict_proba(X_test)[:, 1]
    
    # Metrics
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")
    
    print("Saving model...")
    models_dir = os.path.join(base_dir, '..', 'models')
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(calibrated_pipeline, os.path.join(models_dir, 'student_risk_model.joblib'))
    
    # Save the feature names for explainability reference
    joblib.dump({
        'numeric_features': numeric_features,
        'categorical_features': categorical_features
    }, os.path.join(models_dir, 'feature_schema.joblib'))
    
    print("Training complete! Model saved to models/student_risk_model.joblib")

if __name__ == "__main__":
    train_model()
