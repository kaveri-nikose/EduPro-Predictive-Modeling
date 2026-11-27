from pathlib import Path
import sys
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset/processed/monthly_course_dataset.csv"
MODEL_PATH = ROOT / "models"

def predict_course(course_id, prediction_month):

    # Load course information
    df = pd.read_csv(DATA_PATH)

    course = df[df["CourseID"] == course_id]

    if course.empty:
        raise ValueError(f"Course ID {course_id} not found!")

    # Get static course details
    course = course.iloc[0:1].copy()

    # Add requested prediction month
    month = pd.to_datetime(prediction_month)
    course["Month"] = month
    course["MonthNumber"] = month.month
    course["Quarter"] = month.quarter

    # V1 enrollment features
    categorical_v1 = [
        "CourseCategory", "CourseType", "CourseLevel",
        "PriceBand", "DurationBucket", "CourseRatingTier"
    ]

    numerical = [
        "CoursePrice", "CourseDuration", "CourseRating",
        "DurationNumeric", "CourseLevelEncoded",
        "MonthNumber", "Quarter"
    ]

    features_v1 = categorical_v1 + numerical

    # Load V1 enrollment model and preprocessor
    preprocessor_v1 = joblib.load(
        MODEL_PATH / "preprocessor.pkl"
    )

    enrollment_model = joblib.load(
        MODEL_PATH / "enrollmentcount_ridge_regression.pkl"
    )

    X_v1 = preprocessor_v1.transform(course[features_v1])
    enrollment_raw = float(enrollment_model.predict(X_v1)[0])

    # V2 revenue features
    categorical_v2 = [
        "CourseID", "CourseCategory", "CourseType",
        "CourseLevel", "PriceBand", "DurationBucket",
        "CourseRatingTier"
    ]

    features_v2 = categorical_v2 + numerical

    preprocessor_v2 = joblib.load(
        MODEL_PATH / "preprocessor_v2.pkl"
    )

    revenue_model = joblib.load(
        MODEL_PATH / "totalrevenue_ridge_v2.pkl"
    )

    X_v2 = preprocessor_v2.transform(course[features_v2])
    revenue_raw = float(revenue_model.predict(X_v2)[0])

    # Keep predictions non-negative for display
    enrollment = max(0, round(enrollment_raw))
    revenue = max(0, revenue_raw)

    return {
        "Course ID": course_id,
        "Course Name": course.iloc[0]["CourseName"],
        "Prediction Month": month.strftime("%B %Y"),
        "Predicted Enrollment": enrollment,
        "Predicted Revenue": round(revenue, 2),
        "Raw Enrollment Prediction": round(enrollment_raw, 2),
        "Raw Revenue Prediction": round(revenue_raw, 2)
    }


if __name__ == "__main__":

    result = predict_course("CR00001", "2025-10-01")

    print("\n===== EDUPRO COURSE PREDICTION =====")

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nPrediction engine executed successfully!")
