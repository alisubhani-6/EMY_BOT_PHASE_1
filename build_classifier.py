import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pickle
import warnings
warnings.filterwarnings('ignore')

print("Loading datasets...")

# Dataset 1 - Student burnout (150k rows)
df1 = pd.read_csv("data/student_mental_health_burnout.csv")

# Convert stress_level from text to number
stress_map = {'Low': 2, 'Medium': 5, 'High': 8}
sleep_map = {'Poor': 2, 'Fair': 5, 'Good': 8}

df1['stress_level_num'] = df1['stress_level'].map(stress_map).fillna(5)
df1['sleep_quality_num'] = df1['sleep_quality'].map(sleep_map).fillna(5)

df1['condition'] = df1.apply(lambda r:
    'depression' if r['depression_score'] > 6 else
    'anxiety' if r['anxiety_score'] > 6 else
    'burnout' if r['burnout_level'] == 'High' else
    'normal', axis=1)

df1['severity'] = df1.apply(lambda r:
    'severe' if r['stress_level_num'] > 7 else
    'moderate' if r['stress_level_num'] > 4 else
    'mild', axis=1)

df1 = df1[['age', 'depression_score', 'anxiety_score',
            'stress_level_num', 'sleep_quality_num', 'condition', 'severity']]
df1.columns = ['age', 'depression_score', 'anxiety_score',
               'stress_level', 'sleep_quality', 'condition', 'severity']

print(f"Dataset 1 loaded: {len(df1)} rows")

# Dataset 2 - Student depression (27k rows)
df2 = pd.read_csv("data/Student Depression Dataset.csv")

df2['condition'] = df2['Depression'].apply(
    lambda x: 'depression' if x == 1 else 'normal')
df2['severity'] = df2['Academic Pressure'].apply(lambda x:
    'severe' if x >= 4 else 'moderate' if x >= 2 else 'mild')
df2['depression_score'] = df2['Academic Pressure'] * 2
df2['anxiety_score'] = df2['Work Pressure'] * 2
df2['stress_level'] = df2['Financial Stress']
df2['sleep_quality'] = 5

df2 = df2[['Age', 'depression_score', 'anxiety_score',
            'stress_level', 'sleep_quality', 'condition', 'severity']]
df2.columns = ['age', 'depression_score', 'anxiety_score',
               'stress_level', 'sleep_quality', 'condition', 'severity']

print(f"Dataset 2 loaded: {len(df2)} rows")

# Dataset 3 - PHQ-9 clinical data (16k rows)
df3 = pd.read_csv("data/Dataset_14-day_AA_depression_symptoms_mood_and_PHQ-9.csv")

phq_cols = ['phq1','phq2','phq3','phq4','phq5','phq6','phq7','phq8','phq9']
df3[phq_cols] = df3[phq_cols].fillna(0)
df3['phq_total'] = df3[phq_cols].sum(axis=1)

df3['condition'] = df3['phq_total'].apply(lambda x:
    'depression' if x >= 10 else
    'anxiety' if x >= 5 else
    'normal')
df3['severity'] = df3['phq_total'].apply(lambda x:
    'severe' if x >= 15 else
    'moderate' if x >= 10 else
    'mild')
df3['depression_score'] = df3['phq_total']
df3['anxiety_score'] = df3['phq_total'] * 0.8
df3['stress_level'] = 5
df3['sleep_quality'] = df3['happiness.score'].fillna(5)

df3 = df3[['age', 'depression_score', 'anxiety_score',
            'stress_level', 'sleep_quality', 'condition', 'severity']]
df3['age'] = df3['age'].fillna(20)

print(f"Dataset 3 loaded: {len(df3)} rows")

# Combine all datasets
print("\nCombining all datasets...")
df = pd.concat([df1, df2, df3], ignore_index=True)
df = df.dropna()
df = df.astype({'age': float, 'depression_score': float,
                'anxiety_score': float, 'stress_level': float,
                'sleep_quality': float})

print(f"Total training samples: {len(df)}")
print(f"\nConditions breakdown:")
print(df['condition'].value_counts())
print(f"\nSeverity breakdown:")
print(df['severity'].value_counts())

# Train models
print("\nTraining classifiers... (this may take 2-3 minutes)")
features = ['age', 'depression_score', 'anxiety_score',
            'stress_level', 'sleep_quality']
X = df[features]
y_condition = df['condition']
y_severity = df['severity']

X_train, X_test, yc_train, yc_test, ys_train, ys_test = train_test_split(
    X, y_condition, y_severity, test_size=0.2, random_state=42)

# Condition classifier
print("Training condition classifier...")
condition_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
condition_model.fit(X_train, yc_train)
yc_pred = condition_model.predict(X_test)
print("\nCondition Classifier Accuracy:")
print(classification_report(yc_test, yc_pred))

# Severity classifier
print("Training severity classifier...")
severity_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
severity_model.fit(X_train, ys_train)
ys_pred = severity_model.predict(X_test)
print("\nSeverity Classifier Accuracy:")
print(classification_report(ys_test, ys_pred))

# Save models
print("Saving models...")
with open("condition_model.pkl", "wb") as f:
    pickle.dump(condition_model, f)
with open("severity_model.pkl", "wb") as f:
    pickle.dump(severity_model, f)

print("\n" + "="*50)
print("SUCCESS! Both models saved:")
print("  condition_model.pkl — identifies the condition")
print("  severity_model.pkl  — identifies the severity")
print("="*50)
