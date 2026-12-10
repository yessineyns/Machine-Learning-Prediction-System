# EDA summary (training split)

## Data quality

- raw_rows: 7043
- clean_rows: 7043
- duplicate_customer_ids: 0
- identical_rows_ignoring_id: 22
- blank_total_charges: 11
- churn_rate: 0.265

## Numeric features: mean by churn

|   Churn |   tenure |   MonthlyCharges |   TotalCharges |
|--------:|---------:|-----------------:|---------------:|
|       0 |    37.66 |            61.13 |        2558.14 |
|       1 |    18.05 |            74.67 |        1542.98 |

## Churn rate by category (highest first)

- **gender**: Female 27%, Male 26%
- **SeniorCitizen**: Yes 42%, No 24%
- **Partner**: No 33%, Yes 20%
- **Dependents**: No 31%, Yes 15%
- **PhoneService**: Yes 27%, No 25%
- **MultipleLines**: Yes 28%, No 26%, No phone service 25%
- **InternetService**: Fiber optic 42%, DSL 19%, No 7%
- **OnlineSecurity**: No 42%, Yes 15%, No internet service 7%
- **OnlineBackup**: No 40%, Yes 22%, No internet service 7%
- **DeviceProtection**: No 39%, Yes 23%, No internet service 7%
- **TechSupport**: No 42%, Yes 15%, No internet service 7%
- **StreamingTV**: No 33%, Yes 30%, No internet service 7%
- **StreamingMovies**: No 34%, Yes 30%, No internet service 7%
- **Contract**: Month-to-month 43%, One year 11%, Two year 3%
- **PaperlessBilling**: Yes 34%, No 16%
- **PaymentMethod**: Electronic check 46%, Mailed check 19%, Bank transfer (automatic) 16%, Credit card (automatic) 15%
