# Machine Learning Prediction System: Customer Churn

An end-to-end machine learning application that predicts whether a telecom customer is likely
to stop using the service (churn). It covers the whole workflow: data cleaning, exploratory
analysis, feature engineering, training and comparing models, evaluation, a FastAPI prediction
API and a web dashboard.

![Dashboard](docs/dashboard.png)

## Results at a glance

| | |
|---|---|
| Dataset | IBM Telco Customer Churn, 7,043 customers, 26.5% churn |
| Selected model | Logistic Regression (L2-regularised, `class_weight="balanced"`) |
| Test ROC-AUC | **0.849** |
| Test recall / precision / F1 | **0.746** / 0.539 / 0.626 (decision threshold 0.57) |
| Baseline ("nobody churns") | 73% accuracy, 0% recall |

Numbers come from `models/metrics.json`, written by the training script.

## Quick start

Requires Python 3.10+ (developed on 3.13).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                   # makes the `churn` package importable

# optional: re-run the analysis and training (a trained model is already committed)
python -m churn.eda                # writes plots to reports/figures/
python -m churn.train              # trains, compares, saves models/churn_model.joblib

uvicorn api.main:app --reload      # start the API + dashboard
```

Open http://127.0.0.1:8000 for the dashboard and http://127.0.0.1:8000/docs for interactive API docs.

Run the tests:

```bash
pytest
```

## Project structure

```
data/raw/telco_churn.csv      raw dataset (unchanged download)
src/churn/
  config.py                   paths, column lists, random seed
  data.py                     load, clean, stratified train/validation/test split
  eda.py                      exploratory analysis plots + reports/eda_summary.md
  features.py                 FeatureEngineer + ColumnTransformer, full Pipeline builder
  models.py                   candidate models and hyperparameter grids
  evaluate.py                 metrics, threshold selection, evaluation plots
  train.py                    training / comparison / selection / saving
  predict.py                  load saved model, predict + explain
api/
  main.py                     FastAPI app (routes + static frontend)
  schemas.py                  Pydantic request/response validation
  storage.py                  SQLite prediction history (standard library sqlite3)
frontend/                     index.html, styles.css, app.js (vanilla JS)
models/                       churn_model.joblib + metrics.json
reports/                      figures and EDA summary
tests/                        pytest suite for every module and the API
```

## The ML workflow and why each decision was made

### 1. Data cleaning (`data.py`)
* `TotalCharges` is stored as text and is blank for 11 customers. All 11 have `tenure = 0`:
  they just signed up and have never been billed, so the correct value is **0**, not the mean.
* There are no duplicated customer IDs. 22 rows have identical attributes but different IDs; they are
  different customers with common profiles, so they are **kept**. Dropping them would remove real data.
* `SeniorCitizen` is 0/1 while every other yes/no column is text, so it is converted to `"Yes"/"No"`.

### 2. Splitting and data leakage
Data is split once into **70% train / 15% validation / 15% test**, stratified on the target so each part has
the same 26.5% churn rate. Each part has one job:

| Split | Used for |
|---|---|
| Train | fitting models; 5-fold cross-validation for hyperparameters |
| Validation | comparing tuned models, choosing the winner and the decision threshold |
| Test | one final, honest measurement, after all decisions are made |

*Data leakage* means information from outside the training data sneaks into training, which makes
scores look better than they will be in real use. We avoid it by:
* running EDA on the training split only;
* putting every transformation inside a scikit-learn `Pipeline`, so the scaler's mean and standard
  deviation are learned from training rows only (also inside each cross-validation fold);
* choosing the threshold on validation, never on test.

### 3. Exploratory analysis (`eda.py`)
Key findings on the training split (see `reports/eda_summary.md` and the *Data insights* tab):
* Contract type is the strongest signal: 43% churn on month-to-month vs 3% on two-year contracts.
* Fiber optic customers (42%), electronic check payers (46%) and customers without tech support or online
  security (≈42%) churn much more.
* Churners have shorter tenure (18 vs 38 months on average) and higher monthly charges.
* Gender has almost no effect (27% vs 26%).

### 4. Feature engineering (`features.py`)
* Two new features: `num_addon_services` (how many of the 6 optional services the customer has) and
  `avg_monthly_spend` (`TotalCharges / tenure`).
* Numeric features are standardised (mean 0, std 1) so logistic regression treats them fairly.
* Categorical features are one-hot encoded. Encoding them as 0, 1, 2 would invent an order the model
  would take literally. Unknown categories at prediction time are ignored instead of crashing.

### 5. Models (`models.py`, `train.py`)
| Model | Why it is included |
|---|---|
| Baseline (always "no churn") | the score to beat; shows why accuracy alone misleads |
| Logistic Regression | simple, fast, interpretable linear model |
| Decision Tree | non-linear, easy to visualise, prone to overfitting (depth is limited) |
| Random Forest | many trees on random subsets, averaged; usually strong out of the box |

All models use `class_weight="balanced"` so the minority class (churners) is not ignored.
Hyperparameters are tuned with `GridSearchCV` and stratified 5-fold cross-validation, scored by ROC-AUC.

### 6. Evaluation and model selection (`evaluate.py`)
Accuracy is misleading here: predicting "nobody churns" already scores 73%. We use:

* **Precision**: of the customers we flag, how many really churn (cost: wasted retention offers).
* **Recall**: of the customers who churn, how many we catch (cost: lost customers).
* **F1**: the harmonic mean of precision and recall.
* **ROC-AUC**: how well the model ranks churners above non-churners, independent of any threshold.
* **Confusion matrix**: the raw counts behind these numbers.

Validation results (threshold 0.5):

| Model | CV ROC-AUC | Val ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| Baseline | 0.500 | 0.500 | 0.000 | 0.000 | 0.000 |
| **Logistic Regression** | 0.847 ± 0.005 | 0.830 | 0.751 | 0.505 | 0.604 |
| Decision Tree | 0.830 ± 0.003 | 0.820 | 0.758 | 0.512 | 0.611 |
| Random Forest | 0.847 ± 0.004 | 0.835 | 0.758 | 0.516 | 0.614 |

**Selection rule:** highest validation ROC-AUC, but prefer a simpler model when it is within 0.01.
Random Forest leads by only 0.005, about the size of the cross-validation standard deviation, so the
difference is noise. Logistic Regression wins because it is about 40× faster to train, easier to explain,
and lets us show *why* a customer is at risk.

**Threshold:** a classifier outputs a probability; the yes/no cut-off is a business choice, not a fixed 0.5.
We pick the threshold that maximises F1 on the validation set (0.57). On the test set the model catches
209 of 280 churners, with 179 false alarms.

### 7. Serving (`predict.py`, `api/`)
The saved `models/churn_model.joblib` contains the **entire fitted pipeline** (feature engineering, scaler,
encoder, model) plus the threshold, so the API applies exactly the same transformations as training.
For logistic regression each prediction also returns its main reasons: the features whose
`coefficient × value` pushes the log-odds of churn up the most.

## API reference

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | liveness check |
| GET | `/api/model` | model name, threshold, allowed input values |
| GET | `/api/metrics` | full training report (`metrics.json`) |
| POST | `/api/predict` | predict one customer |
| POST | `/api/predict/batch` | predict up to 1,000 customers (`{"customers": [...]}`) |
| GET | `/api/predictions?limit=20` | recent predictions from SQLite |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/predict -H "Content-Type: application/json" -d '{
  "gender": "Female", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "No",
  "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
  "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
  "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
  "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
  "MonthlyCharges": 95.5, "TotalCharges": 190.0
}'
```

```json
{
  "churn_probability": 0.8783,
  "will_churn": true,
  "risk_level": "high",
  "threshold": 0.5733,
  "top_factors": [
    {"feature": "tenure", "description": "tenure is low", "contribution": 1.486},
    {"feature": "InternetService_Fiber optic", "description": "InternetService: Fiber optic", "contribution": 1.152},
    {"feature": "Contract_Month-to-month", "description": "Contract: Month-to-month", "contribution": 0.7}
  ],
  "model": "Logistic Regression"
}
```

Invalid input (unknown category, negative tenure, missing field) returns HTTP 422 with details.

Optional environment variables: `CHURN_MODEL_PATH`, `CHURN_METRICS_PATH`, `CHURN_DB_PATH`.

## Limitations and possible next steps
* The dataset is a single snapshot; a real system would retrain periodically and monitor drift.
* `MonthlyCharges`, `TotalCharges`, `tenure` and the service columns are correlated, so individual
  logistic regression coefficients should be read with care (e.g. `MonthlyCharges` has a negative
  coefficient because fiber and add-on services already capture the price effect).
* Probabilities are not calibrated after `class_weight="balanced"`; they rank customers well but
  overstate the absolute churn rate. `CalibratedClassifierCV` would fix that.
* The F1-optimal threshold treats false alarms and missed churners as equally costly; with real
  costs (retention offer vs lost revenue) the threshold should be chosen from those.
* The saved model must be loaded with the scikit-learn version pinned in `requirements.txt`.
