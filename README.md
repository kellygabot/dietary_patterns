# Dietary Patterns Clustering Study

Academic machine learning study: **"A Comparative Analysis of K-Means, Gaussian Mixture Models, and HDBSCAN for Clustering Dietary Patterns Using Nutrient Density Normalization."**

Analysis uses the Kaggle NHANES 1988–2018 dietary dataset (`nguyenvy/nhanes-19882018`, pinned to `versions/12`).

## Getting Started

### Prerequisites

- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** (`>=0.13.5`)
- **Python `>=3.13`** (automatically installed and managed by `uv`)

### Installation

```bash
git clone https://github.com/kellygabot/dietary_patterns
cd dietary_patterns
uv sync
```

### Kaggle Authentication

Running notebooks that download `nguyenvy/nhanes-19882018` via `kagglehub` requires Kaggle credentials via one of:

- `~/.kaggle/kaggle.json` (or `~/.kaggle/access_token`)
- Environment variables: `KAGGLE_API_TOKEN` or `KAGGLE_USERNAME` and `KAGGLE_KEY`

Do not commit credential files or `.env` to the repository.

## Notebook Execution Order

Select the `.venv` Python kernel in Jupyter or VS Code and run notebooks in order:

1. `notebooks/eda.ipynb` — Exploratory data analysis on `dietary_clean.csv`
2. `notebooks/feat_sel.ipynb` — Cohort filtering, `SEQN_new` deduplication, and candidate feature selection
3. `notebooks/feat_eng.ipynb` — Nutrient density normalization, scaling, and Dual-View Parquet generation
4. `notebooks/modeling.ipynb` — Orchestrator importing `models/kmeans_model.py`, `models/gmm_model.py`, and `models/hdbscan_model.py`
5. `notebooks/evaluation.ipynb` — Cross-model internal validation and optimal model selection (Objective 3)
6. `notebooks/dri_benchmarking.ipynb` — Cluster characterization and participant-level US NASEM DRI benchmarking (Objective 4)

*(Reference dictionary lookup: `notebooks/dictionary.ipynb`)*

## Streamlit App (`app.py` — Deferred `M4`)

`app.py` is currently a placeholder stub deferred until Milestone `M4` (read-only results explorer over finalized Stage 1–5 outputs). To preview the app:

```bash
uv run streamlit run app.py
```
