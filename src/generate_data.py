import pandas as pd
import numpy as np
import os

def generate_synthetic_data(num_students=5000):
    np.random.seed(42)
    
    print(f"Generating synthetic data for {num_students} students...")
    
    # Generate Base Features
    student_id = [f"STU{str(i).zfill(5)}" for i in range(1, num_students + 1)]
    gender = np.random.choice(['M', 'F', 'Other'], size=num_students, p=[0.48, 0.48, 0.04])
    school_type = np.random.choice(['Public', 'Private', 'Charter'], size=num_students, p=[0.7, 0.2, 0.1])
    parent_edu = np.random.choice(['High School', 'Bachelors', 'Masters', 'PhD'], size=num_students, p=[0.4, 0.4, 0.15, 0.05])
    commute_min = np.random.randint(5, 90, size=num_students)
    
    # Generate Academic Features (correlated)
    # Higher prior GPA means higher attendance, study hours
    prior_gpa = np.clip(np.random.normal(3.0, 0.6, size=num_students), 1.0, 4.0)
    
    attendance_pct = np.clip(prior_gpa * 20 + np.random.normal(15, 10, size=num_students), 40, 100)
    study_hours_wk = np.clip((prior_gpa - 2.0) * 10 + np.random.normal(5, 4, size=num_students), 0, 40)
    
    quiz_avg = np.clip(attendance_pct * 0.7 + study_hours_wk * 0.5 + np.random.normal(10, 10, size=num_students), 0, 100)
    assign_avg = np.clip(attendance_pct * 0.6 + study_hours_wk * 0.8 + np.random.normal(5, 12, size=num_students), 0, 100)
    midterm = np.clip((quiz_avg + assign_avg) / 2 + np.random.normal(0, 8, size=num_students), 0, 100)
    
    # Engagement Features
    on_time_submit_pct = np.clip(attendance_pct * 0.8 + np.random.normal(10, 15, size=num_students), 0, 100)
    lms_logins_wk = np.clip(study_hours_wk * 0.8 + np.random.normal(2, 3, size=num_students), 0, 30)
    forum_posts = np.clip((lms_logins_wk - 5) * 0.5 + np.random.normal(0, 5, size=num_students), 0, 50).astype(int)
    
    # Calculate Final Score (Hidden feature, not used for training)
    final_score = np.clip(
        0.3 * midterm + 0.2 * quiz_avg + 0.2 * assign_avg + 
        0.15 * attendance_pct + 0.1 * study_hours_wk + 
        np.random.normal(0, 5, size=num_students), 
        0, 100
    )
    
    # Target Variables
    passed = (final_score >= 50).astype(int)
    
    def get_grade_band(score):
        if score >= 90: return 'A'
        elif score >= 80: return 'B'
        elif score >= 70: return 'C'
        elif score >= 60: return 'D'
        else: return 'F'
        
    final_grade_band = [get_grade_band(s) for s in final_score]
    
    # Introduce some noise and at-risk edge cases
    # Brilliant students who don't attend class
    edge_cases = np.random.choice(num_students, size=int(num_students * 0.05), replace=False)
    for i in edge_cases:
        attendance_pct[i] = np.random.randint(20, 50)
        midterm[i] = np.random.randint(80, 100)
        passed[i] = 1 # They pass despite low attendance
        
    # Hardworking students who fail
    edge_cases_2 = np.random.choice(num_students, size=int(num_students * 0.05), replace=False)
    for i in edge_cases_2:
        study_hours_wk[i] = np.random.randint(25, 40)
        attendance_pct[i] = np.random.randint(85, 100)
        midterm[i] = np.random.randint(30, 45)
        passed[i] = 0
        final_score[i] = np.random.randint(30, 49)

    df = pd.DataFrame({
        'student_id': student_id,
        'gender': gender,
        'school_type': school_type,
        'parent_edu': parent_edu,
        'commute_min': commute_min,
        'prior_gpa': np.round(prior_gpa, 2),
        'attendance_pct': np.round(attendance_pct, 1),
        'study_hours_wk': np.round(study_hours_wk, 1),
        'quiz_avg': np.round(quiz_avg, 1),
        'assign_avg': np.round(assign_avg, 1),
        'midterm': np.round(midterm, 1),
        'on_time_submit_pct': np.round(on_time_submit_pct, 1),
        'lms_logins_wk': np.round(lms_logins_wk, 1),
        'forum_posts': forum_posts,
        'final_score': np.round(final_score, 1),
        'final_grade_band': final_grade_band,
        'passed': passed
    })

    # Save to data directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, '..', 'data')
    os.makedirs(data_dir, exist_ok=True)
    df.to_csv(os.path.join(data_dir, 'students.csv'), index=False)
    print("Dataset saved to data/students.csv")
    print(f"Shape: {df.shape}")
    print(df['passed'].value_counts(normalize=True))

if __name__ == "__main__":
    generate_synthetic_data()
