import pandas as pd

from student_personalization.data_pipeline import build_learner_profiles
from student_personalization.recommender import recommend_courses


def sample_data():
    users = pd.DataFrame({
        "UserID": ["U1", "U2", "U3"],
        "Age": [20, 24, 22],
        "Gender": ["F", "M", "F"],
        "Email": ["private1@example.com", "private2@example.com", "private3@example.com"],
    })
    courses = pd.DataFrame({
        "CourseID": ["C1", "C2", "C3"],
        "CourseName": ["Python Basics", "Advanced Python", "Design"],
        "CourseCategory": ["Programming", "Programming", "Design"],
        "CourseType": ["Video", "Project", "Video"],
        "CourseLevel": ["Beginner", "Advanced", "Beginner"],
        "CourseRating": [4.5, 4.8, 4.2],
        "CoursePrice": [0, 500, 250],
    })
    transactions = pd.DataFrame({
        "UserID": ["U1", "U2"],
        "CourseID": ["C1", "C2"],
        "TransactionDate": ["2026-01-01", "2026-01-03"],
        "Amount": [0, 500],
    })
    return users, courses, transactions


def test_profiles_are_aggregated_and_private_fields_excluded():
    users, courses, transactions = sample_data()
    profiles, enriched, valid = build_learner_profiles(users, courses, transactions)

    assert len(profiles) == 3
    assert profiles.loc[profiles["UserID"] == "U1", "TotalCoursesEnrolled"].iloc[0] == 1
    assert profiles.loc[profiles["UserID"] == "U3", "TotalCoursesEnrolled"].iloc[0] == 0
    assert "Email" not in profiles.columns
    assert len(valid) == 2
    assert len(enriched) == 2


def test_recommender_excludes_already_enrolled_courses():
    users, courses, transactions = sample_data()
    profiles, enriched, _ = build_learner_profiles(users, courses, transactions)
    clustered = profiles.copy()
    clustered["Cluster"] = [0, 1, 0]

    result = recommend_courses("U1", profiles, clustered, courses, enriched, top_n=5)

    assert "C1" not in set(result["CourseID"])
    assert not result.empty
    assert result["RelevanceScore"].between(0, 1).all()


def test_loader_accepts_separate_csv_files(tmp_path):
    from student_personalization.data_pipeline import load_workbook

    users, courses, transactions = sample_data()
    users.to_csv(tmp_path / "Users.csv", index=False)
    courses.to_csv(tmp_path / "Courses.csv", index=False)
    transactions.to_csv(tmp_path / "Transactions.csv", index=False)

    loaded_users, loaded_courses, loaded_transactions = load_workbook(tmp_path)

    assert len(loaded_users) == 3
    assert len(loaded_courses) == 3
    assert len(loaded_transactions) == 2
