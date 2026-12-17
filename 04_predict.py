import pandas as pd
import joblib


# Load trained model
model = joblib.load("diabetes_gradient_boosting_model.pkl")


print("=" * 55)
print("              DIABETES PREDICTION")
print("=" * 55)

print("\nEnter patient information:\n")


# Collect patient information

patient_data = {
    "Age": float(input("Age: ")),

    "gender": input("Gender: "),

    "smoking_status": input("Smoking status: "),

    "alcohol_consumption_per_week": float(
        input("Alcohol consumption per week: ")
    ),

    "physical_activity_minutes_per_week": float(
        input("Physical activity minutes per week: ")
    ),

    "diet_score": float(
        input("Diet score: ")
    ),

    "sleep_hours_per_day": float(
        input("Sleep hours per day: ")
    ),

    "screen_time_hours_per_day": float(
        input("Screen time hours per day: ")
    ),

    "family_history_diabetes": float(
        input("Family history of diabetes (0/1): ")
    ),

    "hypertension_history": float(
        input("Hypertension history (0/1): ")
    ),

    "cardiovascular_history": float(
        input("Cardiovascular history (0/1): ")
    ),

    "bmi": float(
        input("BMI: ")
    ),

    "waist_to_hip_ratio": float(
        input("Waist-to-hip ratio: ")
    ),

    "systolic_bp": float(
        input("Systolic blood pressure: ")
    ),

    "diastolic_bp": float(
        input("Diastolic blood pressure: ")
    ),

    "heart_rate": float(
        input("Heart rate: ")
    ),

    "cholesterol_total": float(
        input("Total cholesterol: ")
    ),

    "hdl_cholesterol": float(
        input("HDL cholesterol: ")
    ),

    "ldl_cholesterol": float(
        input("LDL cholesterol: ")
    ),

    "triglycerides": float(
        input("Triglycerides: ")
    ),

    "glucose_fasting": float(
        input("Fasting glucose: ")
    ),

    "glucose_postprandial": float(
        input("Postprandial glucose: ")
    ),

    "insulin_level": float(
        input("Insulin level: ")
    ),

    "hba1c": float(
        input("HbA1c: ")
    )
}


# Convert input into DataFrame
patient_df = pd.DataFrame([patient_data])


# Make prediction
prediction = model.predict(patient_df)[0]

probability = model.predict_proba(patient_df)[0][1]


# Display result
print("\n" + "=" * 55)
print("                  RESULT")
print("=" * 55)

if prediction == 1:
    print("\nPrediction : DIABETES")
else:
    print("\nPrediction : NO DIABETES")

print(f"Probability of diabetes : {probability * 100:.2f}%")

print("=" * 55)
