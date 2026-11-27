# Model integration folder

The web app is ready to load the trained K-Means pipeline once the ML teammate supplies it.

## Required files

1. `kmeans_pipeline.joblib` — a fitted scikit-learn `Pipeline` that includes the exact preprocessing steps and fitted K-Means estimator. Its `predict()` method must accept a pandas DataFrame containing the original, unscaled feature columns.
2. `model_metadata.json` — metadata describing the exact raw feature names and optional verified cluster interpretation/evaluation values.

Example `model_metadata.json` (replace the feature list with the final model schema):

```json
{
  "feature_names": [
    "study_hours_per_day",
    "class_attendance_percent",
    "sleep_hours"
  ],
  "cluster_names": {
    "0": "Cluster 0",
    "1": "Cluster 1"
  },
  "cluster_profiles": {
    "0": {"description": "Description written after analyzing the real cluster profile."},
    "1": {"description": "Description written after analyzing the real cluster profile."}
  },
  "evaluation": {
    "silhouette_score": null,
    "inertia": null
  }
}
```

Do not copy the example feature list as the final schema unless it matches the trained model exactly. Do not invent cluster names, descriptions, or evaluation values.
