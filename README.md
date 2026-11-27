# Study Habits Analyzer — CSC 418

A Streamlit interface for exploring the supplied university student dataset and preparing for integration with the team's trained clustering model.

## 1. Project structure

- `app.py`: application entry point and navigation.
- `pages/`: page layouts (Home, Dashboard, Analyze, Model Insights, About).
- `components/`: reusable visual/layout helpers.
- `utils/data_loader.py`: reads and validates the CSV.
- `utils/model_loader.py`: loads the trained K-Means pipeline and metadata.
- `utils/predictions.py`: formats user inputs and calls the saved model.
- `assets/styles.css`: shared visual styling.
- `data/global_university_students.csv`: the dataset supplied by the team.
- `models/`: add the trained model artifacts here when available.

## 2. Run locally

Open a terminal in this folder, then run:

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**

```bat
.venv\Scripts\activate.bat
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the app:

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`). Open that URL in your browser.

## 3. Current status

- Home page: implemented.
- Dataset dashboard: connected to the bundled CSV.
- Analyze form: implemented with provisional candidate features.
- Real prediction: intentionally unavailable until the trained K-Means pipeline is supplied.
- Model insights: methodology explanation implemented; real evaluation values pending.
- About page: implemented.

## 4. Important ML integration contract

The Analyze form currently uses 12 candidate numerical features. This is provisional. The ML team must confirm the final feature schema after EDA and model evaluation.

Preferred model artifact:

`models/kmeans_pipeline.joblib`

It must be a fitted scikit-learn `Pipeline` containing the same preprocessing steps and fitted K-Means model used during training. Its `predict()` method must accept a DataFrame with the raw feature columns.

Also provide:

`models/model_metadata.json`

This JSON file must contain `feature_names` in the exact order expected by the trained pipeline. Optional `cluster_names`, `cluster_profiles`, and `evaluation` fields can be supplied after the analysis is complete.

See `models/README.md` for the metadata format.

Do not retrain a model or fit a new scaler on user input inside the web app.

## 5. Notes about the dataset

The dashboard computes descriptive statistics from the provided CSV. The missing values in `favorite_AI_tool` are shown rather than automatically imputed. The app excludes `student_id` from the preview and does not use GPA or assessment scores as default clustering inputs.

Verify the dataset source, collection method, license, and limitations before writing final claims in the university report.
