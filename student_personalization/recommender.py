import pandas as pd


def recommend_courses(user_id, profiles, clustered_profiles, courses, enriched_transactions, top_n=5):
    """Rank unseen courses using learner preferences, cluster popularity and ratings."""
    user_id = str(user_id)
    profile_rows = profiles[profiles["UserID"].astype(str) == user_id]
    if profile_rows.empty:
        raise ValueError(f"Unknown UserID: {user_id}")

    profile = profile_rows.iloc[0]
    cluster_row = clustered_profiles[clustered_profiles["UserID"].astype(str) == user_id]
    cluster_id = int(cluster_row.iloc[0]["Cluster"]) if not cluster_row.empty else None

    enrolled_ids = set(
        enriched_transactions.loc[
            enriched_transactions["UserID"].astype(str) == user_id, "CourseID"
        ].astype(str)
    )
    catalogue = courses.copy()
    catalogue["CourseID"] = catalogue["CourseID"].astype(str)
    candidates = catalogue[~catalogue["CourseID"].isin(enrolled_ids)].copy()
    if candidates.empty:
        return candidates.assign(RelevanceScore=pd.Series(dtype=float))

    cluster_users = set(
        clustered_profiles.loc[clustered_profiles["Cluster"] == cluster_id, "UserID"].astype(str)
    ) if cluster_id is not None else {user_id}

    cluster_history = enriched_transactions[
        enriched_transactions["UserID"].astype(str).isin(cluster_users)
    ]
    popularity = cluster_history["CourseID"].astype(str).value_counts(normalize=True)

    category_match = candidates["CourseCategory"].fillna("").astype(str).eq(
        str(profile["PreferredCourseCategory"])
    ).astype(float)
    level_match = candidates["CourseLevel"].fillna("").astype(str).eq(
        str(profile["PreferredCourseLevel"])
    ).astype(float)
    rating = pd.to_numeric(candidates["CourseRating"], errors="coerce").fillna(0).clip(0, 5) / 5
    cluster_popularity = candidates["CourseID"].map(popularity).fillna(0)
    if cluster_popularity.max() > 0:
        cluster_popularity = cluster_popularity / cluster_popularity.max()

    candidates["RelevanceScore"] = (
        0.40 * category_match
        + 0.25 * level_match
        + 0.20 * rating
        + 0.15 * cluster_popularity
    )
    candidates["ClusterPopularity"] = candidates["CourseID"].map(popularity).fillna(0)
    return candidates.sort_values(
        ["RelevanceScore", "CourseRating"], ascending=False
    ).head(int(top_n)).reset_index(drop=True)
