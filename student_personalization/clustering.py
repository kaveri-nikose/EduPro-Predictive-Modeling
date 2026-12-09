import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "Age", "TotalCoursesEnrolled", "TotalEnrollments",
    "AverageCoursesPerCategory", "EnrollmentFrequency",
    "AverageCourseRating", "AverageSpending", "TotalSpending",
    "CategoryDiversity", "LearningDepthIndex",
]
CATEGORICAL_FEATURES = ["Gender", "PreferredCourseCategory", "PreferredCourseLevel"]


def prepare_matrix(profiles):
    numeric = [c for c in NUMERIC_FEATURES if c in profiles.columns]
    categorical = [c for c in CATEGORICAL_FEATURES if c in profiles.columns]
    transformer = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    matrix = transformer.fit_transform(profiles[numeric + categorical])
    return matrix, transformer


def evaluate_cluster_counts(matrix, min_k=2, max_k=8, random_state=42):
    n_samples = matrix.shape[0]
    if n_samples < 3:
        raise ValueError("At least 3 learner profiles are required for clustering.")
    upper = min(max_k, n_samples - 1)
    results = []
    for k in range(min_k, upper + 1):
        labels = KMeans(n_clusters=k, random_state=random_state, n_init=20).fit_predict(matrix)
        if len(np.unique(labels)) > 1:
            results.append({
                "k": k,
                "inertia": float(KMeans(n_clusters=k, random_state=random_state, n_init=20).fit(matrix).inertia_),
                "silhouette": float(silhouette_score(matrix, labels)),
            })
    if not results:
        raise ValueError("Unable to evaluate valid cluster counts for this dataset.")
    return pd.DataFrame(results)


def fit_segmentation(profiles, k=None, random_state=42):
    matrix, transformer = prepare_matrix(profiles)
    scores = evaluate_cluster_counts(matrix)
    if k is None:
        k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
    if k < 2 or k >= len(profiles):
        raise ValueError("Choose a cluster count between 2 and number of learners - 1.")

    model = KMeans(n_clusters=int(k), random_state=random_state, n_init=20)
    labels = model.fit_predict(matrix)
    clustered = profiles.copy()
    clustered["Cluster"] = labels

    # Hierarchical clustering is a validation comparison, not a second production label.
    hierarchical_labels = AgglomerativeClustering(n_clusters=int(k), linkage="ward").fit_predict(matrix)
    hierarchical_score = (
        float(silhouette_score(matrix, hierarchical_labels))
        if len(np.unique(hierarchical_labels)) > 1 else float("nan")
    )
    metrics = {
        "kmeans_silhouette": float(silhouette_score(matrix, labels)),
        "hierarchical_silhouette": hierarchical_score,
        "selected_k": int(k),
    }
    return clustered, scores, metrics, model, transformer
