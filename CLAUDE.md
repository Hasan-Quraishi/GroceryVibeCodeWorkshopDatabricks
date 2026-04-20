# CLAUDE.md — Grocery Intelligence Platform (DS Track)

## Team
- **Team:** hasan-jithin
- **Unity Catalog schema:** `workshop_vibe_coding.hasan_jithin`
  (UC schemas can't contain hyphens, so the code-level identifier is underscored.)
- **Display name:** hasan-jithin

All UC paths resolve from `src/config.py` — update that single file if the
catalog or schema moves.

## Project
Forecast Australian retail turnover (monthly, by state × industry) using
lag, seasonal, and growth features. Pipeline: gold tables → feature table →
trained + registered model → serving endpoint → prediction web app.

## Tech Stack
- **Feature engineering:** PySpark Window functions (lag, quarter, growth)
- **Modelling:** scikit-learn `RandomForestRegressor` and `xgboost.XGBRegressor`
- **Tracking:** MLflow (autolog for model flavours; manual `log_param` / `log_metric` / `log_artifact` for feature-engineering and EDA runs)
- **Registry:** Unity Catalog Model Registry via `mlflow.register_model`
- **Serving:** Databricks Model Serving (serverless endpoint)
- **App:** FastAPI + Pydantic + Tailwind (CDN) + htmx (CDN)
- **Deployment:** `databricks apps deploy` for the app; `databricks serving-endpoints create` for the endpoint
- **Packaging:** `uv` (never `pip install` directly)
- **Testing:** pytest — pure-Python tests in `test_*_local.py` run without Spark; `test_*.py` run with a local SparkSession fixture

## Data
- **Source (gold):** `workshop_vibe_coding.hasan_jithin.retail_summary` and `food_inflation_yoy`
- **Feature table:** `workshop_vibe_coding.hasan_jithin.retail_features`
- **Model:** `workshop_vibe_coding.hasan_jithin.retail_forecast_model`
- **Serving endpoint:** `grocery-forecast-hasan-jithin`

### Fallback when the workshop catalog isn't available
`src/features/synthetic.py` generates a realistic 36-month dataset with an
embedded December spike, Jan dip, winter dip, and 2% annual trend. Every
loader takes a `source` argument (`"uc"` or `"synthetic"`), so the same
code paths run locally or on the cluster.

## Rules
- Always use PySpark for feature engineering on the cluster — pandas only
  for small DataFrames after `.toPandas()` for plotting.
- Time-series splits: always chronological (last 20% of months as test).
  Never `train_test_split(shuffle=True)` — it leaks future into training.
- Parameterized SQL only. Never string-concat into SQL.
- Write tests BEFORE implementation. The pure-Python `*_local.py` tests
  are the fast feedback loop; PySpark tests run less often.
- Don't change functions that already pass tests.
- Keep solutions minimal. No speculative flexibility.

## Structure
```
.
├── CLAUDE.md, README.md, pyproject.toml, .gitignore
├── src/
│   ├── config.py                  # single source of truth for UC paths + names
│   ├── features/
│   │   ├── logic.py               # pure-Python math (no Spark)
│   │   ├── pipeline.py            # PySpark Window pipeline, writes feature table
│   │   └── synthetic.py           # 36-month fallback dataset
│   ├── eda/analyze.py             # correlation + trend plots, logs to MLflow
│   ├── train/train_model.py       # RF + XGB with autolog, compares metrics
│   ├── register/register_model.py # best run → UC Model Registry
│   └── serve/
│       ├── create_endpoint.py     # databricks-sdk serving endpoint create
│       └── invoke_endpoint.py     # sample inference POST
├── app/                           # FastAPI + Tailwind prediction app
│   ├── app.py, app.yaml, requirements.txt
│   └── static/index.html
└── tests/
    ├── conftest.py                # SparkSession + synthetic fixtures
    ├── test_features_local.py     # pure-Python, sub-second
    ├── test_features.py           # PySpark Window functions
    ├── test_model_local.py        # sklearn + xgboost on synthetic data
    └── test_model.py              # end-to-end with feature table shape
```

## Run
```bash
uv sync                                            # install deps
uv run pytest tests/test_features_local.py -q      # fast loop
uv run pytest tests/test_model_local.py -q
uv run pytest -q                                   # everything (needs Java for Spark)
uv run python -m src.train.train_model             # train + log to MLflow
uv run python -m src.eda.analyze                   # correlation + plots
```

MLflow defaults to the local `./mlruns/` store. Set
`MLFLOW_TRACKING_URI=databricks` + `DATABRICKS_HOST` / `DATABRICKS_TOKEN`
to log to a workspace.
