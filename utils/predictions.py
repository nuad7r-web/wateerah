from utils.data_loader import CLUSTER_DESCRIPTIONS
from utils.preprocessing import preprocess_user_input


def predict_user_cluster(artifacts: dict, user_values: dict) -> dict:
  """توقع المجموعة السلوكية للطالب وإرجاع خصائصها للمقارنة."""
  metadata = artifacts["metadata"]
  features = metadata["features"]

  scaled_input = preprocess_user_input(
      user_values=user_values,
      features=features,
      iqr_lower=metadata["iqr_lower"],
      iqr_upper=metadata["iqr_upper"],
      scaler=artifacts["scaler"],
  )

  cluster_id = int(artifacts["model"].predict(scaled_input)[0])
  desc_info = CLUSTER_DESCRIPTIONS.get(
      cluster_id,
      {
          "title": f"Cluster {cluster_id}",
          "summary": "Behavioral pattern identified by K-Means clustering.",
      },
  )

  profiles = metadata.get("cluster_profiles", {})
  cluster_stats = profiles.get(str(cluster_id)) or profiles.get(cluster_id, {})

  return {
      "cluster_id": cluster_id,
      "title": desc_info["title"],
      "summary": desc_info["summary"],
      "cluster_stats": cluster_stats,
  }