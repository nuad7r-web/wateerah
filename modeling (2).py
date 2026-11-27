from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

FEATURES = ['study_hours_per_day', 'class_attendance_percent', 'sleep_hours', 'screen_time_hours']

def metrics(X, labels):
    if not 1 < len(np.unique(labels)) < len(labels):
        return [np.nan] * 3
    return [silhouette_score(X, labels), davies_bouldin_score(X, labels), calinski_harabasz_score(X, labels)]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    candidates = [base / 'cleaned_students_data.csv', base / 'cleaned_students_data(1).csv']
    path = args.data or next((p for p in candidates if p.exists()), candidates[0])
    df = pd.read_csv(path)
    X = df[FEATURES].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError('Selected features must contain finite numbers and no missing values.')
    train, remaining = train_test_split(X, test_size=0.4, random_state=42)
    validation, test = train_test_split(remaining, test_size=0.5, random_state=42)
    print(f'Train: {len(train)}, validation: {len(validation)}, test: {len(test)}')

    # Fit preprocessing only on the training partition.
    q1, q3 = train.quantile(.25), train.quantile(.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    def clip(frame):
        return frame.clip(lower=lower, upper=upper, axis=1)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(clip(train))
    val_scaled = scaler.transform(clip(validation))
    test_scaled = scaler.transform(clip(test))

    # Select K using validation only; test data remains unused.
    selection = []
    for k in range(2, 9):
        model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(train_scaled)
        selection.append([k, model.inertia_, metrics(val_scaled, model.predict(val_scaled))[0]])
    selection = pd.DataFrame(selection, columns=['K', 'Training inertia', 'Validation silhouette'])
    best_k = 3
    print('\nK selection:\n', selection.round(3).to_string(index=False))
    print('\nSelected K:', best_k)

    # All three models can be compared internally on the same training data.
    # Ward has no native predict method for unseen students.
    models = {
        'K-means': KMeans(n_clusters=best_k, random_state=42, n_init=10),
        'Hierarchical (Ward)': AgglomerativeClustering(n_clusters=best_k, linkage='ward'),
        'Gaussian Mixture': GaussianMixture(n_components=best_k, random_state=42)
    }
    columns = ['Model', 'Silhouette', 'Davies-Bouldin', 'Calinski-Harabasz']
    rows, fitted = [], {}
    for name, model in models.items():
        labels = model.fit_predict(train_scaled)
        rows.append([name] + metrics(train_scaled, labels))
        fitted[name] = model
    comparison = pd.DataFrame(rows, columns=columns)
    print('\nTraining comparison (internal metrics):\n', comparison.round(3).to_string(index=False))

    # Choose between models supporting unseen-data prediction on validation.
    val_rows = []
    for name in ['K-means', 'Gaussian Mixture']:
        val_rows.append([name] + metrics(val_scaled, fitted[name].predict(val_scaled)))
    val_results = pd.DataFrame(val_rows, columns=columns)
    winner = val_results.loc[val_results['Silhouette'].idxmax(), 'Model']
    print('\nValidation comparison:\n', val_results.round(3).to_string(index=False))
    print('Ward is a training-only comparison; it has no native predict().')
    final = fitted[winner]
    test_results = pd.DataFrame([[winner] + metrics(test_scaled, final.predict(test_scaled))], columns=columns)
    print('\nFinal held-out test:\n', test_results.round(3).to_string(index=False))

    # Descriptive profiles use original units; GPA was never a model input.
    labeled = df.copy()
    labeled['cluster'] = final.predict(scaler.transform(clip(X)))
    profile_columns = FEATURES + (['GPA'] if 'GPA' in df else [])
    profile = labeled.groupby('cluster')[profile_columns].mean()
    profile['size'] = labeled.groupby('cluster').size()
    print('\nAll-student descriptive profiles:\n', profile.round(2).to_string())
    out = base / 'modeling_results'
    out.mkdir(exist_ok=True)
    for name, table in [('k_selection', selection), ('training_comparison', comparison), ('validation_comparison', val_results), ('test_results', test_results)]:
        table.to_csv(out / f'{name}.csv', index=False)
    profile.to_csv(out / 'cluster_profiles.csv')
    labeled.to_csv(out / 'students_with_clusters.csv', index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(selection['K'], selection['Training inertia'], 'o-')
    ax[0].set(title='Elbow: training data', xlabel='K', ylabel='Inertia')
    ax[1].plot(selection['K'], selection['Validation silhouette'], 'o-')
    ax[1].set(title='K selection: validation data', xlabel='K', ylabel='Silhouette')
    fig.tight_layout()
    fig.savefig(out / 'k_selection.png', dpi=160)
    if not args.no_show:
        plt.show()
    plt.close(fig)
    import json
    import joblib

    models_dir = base / 'models'
    models_dir.mkdir(exist_ok=True)
    joblib.dump(final, models_dir / 'kmeans_model.joblib')
    joblib.dump(scaler, models_dir / 'scaler.joblib')
    metadata = {
        'features': FEATURES,
        'best_k': int(best_k),
        'iqr_lower': lower.to_dict(),
        'iqr_upper': upper.to_dict(),
        'cluster_profiles': profile.round(4).to_dict(orient='index')
    }
    with open(models_dir / 'model_metadata.json', 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4)
    print('\nSaved results to:', out)

if __name__ == '__main__':
    main()
