import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pickle
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("Building EMY Classifier V2 - Upgraded")
print("="*60)

all_data = []

# ── DATASET 1: Student Burnout (150k) ──────────────────────
print("\nLoading student burnout data...")
df = pd.read_csv("data/student_mental_health_burnout.csv")
stress_map = {'Low': 2, 'Medium': 5, 'High': 8}
sleep_map = {'Poor': 2, 'Fair': 5, 'Good': 8}
df['stress_num'] = df['stress_level'].map(stress_map).fillna(5)
df['sleep_num'] = df['sleep_quality'].map(sleep_map).fillna(5)
df['condition'] = df.apply(lambda r:
    'depression' if r['depression_score'] > 6 else
    'anxiety' if r['anxiety_score'] > 6 else
    'burnout' if r['burnout_level'] == 'High' else
    'normal', axis=1)
df['severity'] = df['stress_num'].apply(lambda x:
    'severe' if x > 7 else 'moderate' if x > 4 else 'mild')
df = df[['age','depression_score','anxiety_score',
         'stress_num','sleep_num','condition','severity']]
df.columns = ['age','depression_score','anxiety_score',
              'stress_level','sleep_quality','condition','severity']
all_data.append(df)
print(f"  Loaded: {len(df)} rows")

# ── DATASET 2: Student Depression (27k) ───────────────────
print("Loading student depression data...")
df = pd.read_csv("data/Student Depression Dataset.csv")
df['condition'] = df['Depression'].apply(
    lambda x: 'depression' if x == 1 else 'normal')
df['severity'] = df['Academic Pressure'].apply(lambda x:
    'severe' if x >= 4 else 'moderate' if x >= 2 else 'mild')
df['depression_score'] = df['Academic Pressure'] * 2
df['anxiety_score'] = df['Work Pressure'] * 2
df['stress_level'] = df['Financial Stress']
df['sleep_quality'] = 5
df = df[['Age','depression_score','anxiety_score',
         'stress_level','sleep_quality','condition','severity']]
df.columns = ['age','depression_score','anxiety_score',
              'stress_level','sleep_quality','condition','severity']
all_data.append(df)
print(f"  Loaded: {len(df)} rows")

# ── DATASET 3: PHQ-9 Clinical (16k) ───────────────────────
print("Loading PHQ-9 clinical data...")
df = pd.read_csv("data/Dataset_14-day_AA_depression_symptoms_mood_and_PHQ-9.csv")
phq_cols = ['phq1','phq2','phq3','phq4','phq5','phq6','phq7','phq8','phq9']
df[phq_cols] = df[phq_cols].fillna(0)
df['phq_total'] = df[phq_cols].sum(axis=1)
df['condition'] = df['phq_total'].apply(lambda x:
    'depression' if x >= 10 else
    'anxiety' if x >= 5 else 'normal')
df['severity'] = df['phq_total'].apply(lambda x:
    'severe' if x >= 15 else
    'moderate' if x >= 10 else 'mild')
df['depression_score'] = df['phq_total']
df['anxiety_score'] = df['phq_total'] * 0.8
df['stress_level'] = 5
df['sleep_quality'] = df['happiness.score'].fillna(5)
df['age'] = df['age'].fillna(20)
df = df[['age','depression_score','anxiety_score',
         'stress_level','sleep_quality','condition','severity']]
all_data.append(df)
print(f"  Loaded: {len(df)} rows")

# ── DATASET 4: Enhanced Anxiety (11k) ─────────────────────
print("Loading enhanced anxiety data...")
df = pd.read_csv("data/enhanced_anxiety_dataset.csv")
df['condition'] = df['Anxiety Level (1-10)'].apply(lambda x:
    'anxiety' if x >= 6 else 'normal')
df['severity'] = df['Anxiety Level (1-10)'].apply(lambda x:
    'severe' if x >= 8 else
    'moderate' if x >= 6 else 'mild')
df['depression_score'] = df['Stress Level (1-10)'] * 0.8
df['anxiety_score'] = df['Anxiety Level (1-10)']
df['stress_level'] = df['Stress Level (1-10)']
df['sleep_quality'] = df['Sleep Hours'].apply(
    lambda x: 8 if x >= 7 else 5 if x >= 5 else 2)
df = df[['Age','depression_score','anxiety_score',
         'stress_level','sleep_quality','condition','severity']]
df.columns = ['age','depression_score','anxiety_score',
              'stress_level','sleep_quality','condition','severity']
all_data.append(df)
print(f"  Loaded: {len(df)} rows")

# ── DATASET 5: Family Anxiety (11k) ───────────────────────
print("Loading family anxiety data...")
df = pd.read_csv("data/family_anxiety_14_dataset.csv")
df['condition'] = df['Anxiety Level (1-10)'].apply(lambda x:
    'anxiety' if x >= 6 else 'normal')
df['severity'] = df['Anxiety Level (1-10)'].apply(lambda x:
    'severe' if x >= 8 else
    'moderate' if x >= 6 else 'mild')
df['depression_score'] = df['Stress Level (1-10)'] * 0.8
df['anxiety_score'] = df['Anxiety Level (1-10)']
df['stress_level'] = df['Stress Level (1-10)']
df['sleep_quality'] = df['Sleep Hours'].apply(
    lambda x: 8 if x >= 7 else 5 if x >= 5 else 2)
df = df[['Age','depression_score','anxiety_score',
         'stress_level','sleep_quality','condition','severity']]
df.columns = ['age','depression_score','anxiety_score',
              'stress_level','sleep_quality','condition','severity']
all_data.append(df)
print(f"  Loaded: {len(df)} rows")

# ── DATASET 6: Panic Attack (1.2k) ────────────────────────
print("Loading panic attack data...")
df = pd.read_csv("data/Panic_Attack_Extra_Feature_Version.csv")
df['condition'] = df['Panic_Attack_Severity'].apply(lambda x:
    'panic_attack' if str(x).lower() in ['high','severe','moderate'] else
    'anxiety')
df['severity'] = df['Panic_Attack_Severity'].apply(lambda x:
    'severe' if str(x).lower() in ['high','severe'] else
    'moderate' if str(x).lower() == 'moderate' else 'mild')
df['depression_score'] = df['Symptom_Count'] * 0.8
df['anxiety_score'] = df['Panic_Attack_Frequency']
df['stress_level'] = df['Symptom_Count']
df['sleep_quality'] = df['Sleep_Hours'].apply(
    lambda x: 8 if x >= 7 else 5 if x >= 5 else 2)
df = df[['Age','depression_score','anxiety_score',
         'stress_level','sleep_quality','condition','severity']]
df.columns = ['age','depression_score','anxiety_score',
              'stress_level','sleep_quality','condition','severity']
all_data.append(df)
print(f"  Loaded: {len(df)} rows")

# ── DATASET 7: Mental Health Risk (25k) ───────────────────
print("Loading mental health risk data...")
df = pd.read_csv("data/mental_health_risk_dataset.csv")
df['condition'] = df.apply(lambda r:
    'panic_attack' if r['panic_attack_history'] == 1 and r['anxiety_score'] > 6 else
    'depression' if r['depression_score'] > 6 else
    'anxiety' if r['anxiety_score'] > 6 else
    'normal', axis=1)
df['severity'] = df['stress_level'].apply(lambda x:
    'severe' if x > 7 else 'moderate' if x > 4 else 'mild')
df['sleep_quality'] = df['sleep_hours'].apply(
    lambda x: 8 if x >= 7 else 5 if x >= 5 else 2)
df = df[['age','depression_score','anxiety_score',
         'stress_level','sleep_quality','condition','severity']]
all_data.append(df)
print(f"  Loaded: {len(df)} rows")

# ── DATASET 8: Students Survey (7k) ───────────────────────
print("Loading students survey data...")
df = pd.read_csv("data/students_mental_health_survey.csv")
stress_map2 = {'Low': 2, 'Moderate': 5, 'High': 8}
sleep_map2 = {'Poor': 2, 'Average': 5, 'Good': 8}
df['stress_num'] = df['Stress_Level'].map(stress_map2).fillna(5)
df['sleep_num'] = df['Sleep_Quality'].map(sleep_map2).fillna(5)
df['condition'] = df.apply(lambda r:
    'depression' if r['Depression_Score'] > 6 else
    'anxiety' if r['Anxiety_Score'] > 6 else 'normal', axis=1)
df['severity'] = df['stress_num'].apply(lambda x:
    'severe' if x > 7 else 'moderate' if x > 4 else 'mild')
df = df[['Age','Depression_Score','Anxiety_Score',
         'stress_num','sleep_num','condition','severity']]
df.columns = ['age','depression_score','anxiety_score',
              'stress_level','sleep_quality','condition','severity']
all_data.append(df)
print(f"  Loaded: {len(df)} rows")

# ── COMBINE ALL ────────────────────────────────────────────
print("\nCombining all datasets...")
final_df = pd.concat(all_data, ignore_index=True)
final_df = final_df.dropna()
for col in ['age','depression_score','anxiety_score',
            'stress_level','sleep_quality']:
    final_df[col] = pd.to_numeric(final_df[col], errors='coerce')
final_df = final_df.dropna()

print(f"\nTotal training samples: {len(final_df)}")
print(f"\nConditions breakdown:")
print(final_df['condition'].value_counts())
print(f"\nSeverity breakdown:")
print(final_df['severity'].value_counts())

# ── TRAIN ──────────────────────────────────────────────────
print("\nTraining classifiers...")
features = ['age','depression_score','anxiety_score',
            'stress_level','sleep_quality']
X = final_df[features]
y_condition = final_df['condition']
y_severity = final_df['severity']

X_train, X_test, yc_train, yc_test, ys_train, ys_test = train_test_split(
    X, y_condition, y_severity, test_size=0.2, random_state=42)

print("Training condition classifier...")
condition_model = RandomForestClassifier(
    n_estimators=200, random_state=42, n_jobs=-1)
condition_model.fit(X_train, yc_train)
yc_pred = condition_model.predict(X_test)
print("\nCondition Classifier Results:")
print(classification_report(yc_test, yc_pred))

print("Training severity classifier...")
severity_model = RandomForestClassifier(
    n_estimators=200, random_state=42, n_jobs=-1)
severity_model.fit(X_train, ys_train)
ys_pred = severity_model.predict(X_test)
print("\nSeverity Classifier Results:")
print(classification_report(ys_test, ys_pred))

# ── SAVE ───────────────────────────────────────────────────
print("Saving upgraded models...")
with open("condition_model.pkl", "wb") as f:
    pickle.dump(condition_model, f)
with open("severity_model.pkl", "wb") as f:
    pickle.dump(severity_model, f)

print("\n" + "="*60)
print("SUCCESS! EMY Classifier V2 saved!")
print("Now detects: depression, anxiety, panic_attack, burnout, normal")
print("="*60)
