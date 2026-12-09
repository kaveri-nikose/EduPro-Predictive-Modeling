# EduPro — Student Segmentation & Personalized Course Recommendations

This is an **add-on module** to the existing EduPro predictive analytics repository. It does not replace the original course-demand/revenue forecasting dashboard, API, models, notebooks, or reports.

## Dataset

Use either the original Excel workbook at `dataset/raw/EduPro Online Platform.xlsx` (with `Users`, `Courses`, and `Transactions` sheets), or place three separate files in `dataset/raw/`: `Users.csv`, `Courses.csv`, and `Transactions.csv`. The `Teachers` sheet/file is optional and is not used to create learner segments. Keep raw data local; `dataset/raw/` is ignored by Git because the Users data may contain personal information such as email addresses.

Expected core columns:
- Users: `UserID`, `Age`, `Gender`
- Courses: `CourseID`, `CourseCategory`, `CourseType`, `CourseLevel`, `CourseRating`
- Transactions: `UserID`, `CourseID`, `TransactionDate`, `Amount`

Additional columns are allowed. User names and email addresses are deliberately excluded from model features.

## Run

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip install openpyxl  # only required for Excel workbook input
streamlit run student_personalization/app.py
```

## Method

1. Join transactions to course metadata and aggregate at learner level.
2. Build engagement, preference, spending, diversity, and learning-depth features.
3. Scale numeric variables and one-hot encode categorical variables.
4. Select a K-Means cluster count using inertia and silhouette score.
5. Fit a hierarchical clustering validation model and compare silhouette scores.
6. Recommend not-yet-enrolled courses using learner preferences, cluster popularity, and course ratings.

Zero-amount transactions are retained: they may represent free courses and are not automatically treated as errors.

## Evaluation notes

- Silhouette score measures separation/cohesion of clusters; it does not prove business impact.
- The recommendation ranking is a transparent relevance heuristic. Precision@K requires held-out future interactions or another labelled relevance set.
- Engagement lift is not claimed unless a valid before/after or experimental comparison is available.
