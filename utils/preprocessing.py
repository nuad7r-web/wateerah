import numpy as np
import pandas as pd


def preprocess_user_input(
    user_values: dict,
    features: list[str],
    iqr_lower: dict,
    iqr_upper: dict,
    scaler,
) -> np.ndarray:
  """تطبيق نفس خطوات المعالجة المسبقة المستخدمة في التدريب:

  1. ترتيب الخصائص بنفس تسلسل التدريب.
  2. قص القيم المتطرفة (IQR Clipping) باستخدام حدود بيانات التدريب.
  3. توحيد المقاييس باستخدام StandardScaler المدرب.
  """
  row = pd.DataFrame([{feat: float(user_values[feat]) for feat in features}])

  lower_series = pd.Series({feat: float(iqr_lower[feat]) for feat in features})
  upper_series = pd.Series({feat: float(iqr_upper[feat]) for feat in features})
  clipped_row = row.clip(lower=lower_series, upper=upper_series, axis=1)

  scaled_array = scaler.transform(clipped_row)
  return scaled_array