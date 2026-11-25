\## Project Structure

ml-nextday-fatiguescore-predictor/

│

├── data/

│   ├── raw/

│   │   └── bedtime\_screentime\_sleep\_debt.csv

│   └── cleaned/

│       └── sleep\_data\_cleaned.csv

│

├── Src/

│   ├── Feature\_engineering.py

│   ├── nextday\_fatigue\_score\_prediction\_Model(approach1\_no need to use).py

│   ├── nextday\_fatigue\_score\_prediction\_Model.py

│   └── predict\_fatigue.py

│

├── results/

│   ├── feature\_engineering/

│   │   ├── fatigue\_by\_sleep\_duration.png

│   │   ├── fatigue\_distribution.png

│   │   └── fatigue\_feature\_correlation.png

│   │

│   └── model/

│       ├── actual\_vs\_predicted.png

│       ├── feature\_importances.png

│       ├── lr\_loss\_curve.png

│       ├── metric\_comparison.png

│       ├── model\_config.json

│       └── xgb\_fatigue\_model.json

│

├── project report/

│   └── Sleep\_Fatigue\_Prediction\_Report.pdf

│

├── Fatigue\_Prediction\_Project\_Checkpoints.docx

├── ML\_Project\_Proposal.pdf

├── Project UI.png

├── .gitignore

└── README.md



\## Source Code Description



| File | Description |



| `Feature\_engineering.py` | Data cleaning, validation, exploratory data analysis and cleaned dataset generation. |

| `nextday\_fatigue\_score\_prediction\_Model(approach1\_no need to use).py` | Initial experimental approach using different feature subsets across regression models. Retained for comparison and reference. |

| `nextday\_fatigue\_score\_prediction\_Model.py` | Final modelling approach using a consistent feature set, model evaluation, cross-validation, imputation analysis and XGBoost model export. |

| `predict\_fatigue.py` | Loads the trained XGBoost model and generates fatigue predictions without retraining. |



\## Results Directory



\### Feature Engineering Results



\- `fatigue\_distribution.png`: Distribution of next-day fatigue scores.

\- `fatigue\_feature\_correlation.png`: Correlation between input features and fatigue scores.

\- `fatigue\_by\_sleep\_duration.png`: Average fatigue across sleep duration groups.



\### Model Results



\- `actual\_vs\_predicted.png`: Comparison of actual and predicted fatigue scores.

\- `feature\_importances.png`: Model-based feature importance.

\- `lr\_loss\_curve.png`: Convergence of Linear Regression implemented from scratch.

\- `metric\_comparison.png`: Performance comparison across regression models.

\- `model\_config.json`: Model input feature order and imputation configuration.

\- `xgb\_fatigue\_model.json`: Trained XGBoost model selected for deployment.



\## How to Run the Project



\### Step 1: Install Dependencies



```bash

pip install pandas numpy matplotlib scikit-learn xgboost

```



\### Step 2: Prepare the Dataset



Place the raw dataset inside:



```text

data/raw/

```



\### Step 3: Data Cleaning and Feature Engineering



```bash

python Src/Feature\_engineering.py

```



This generates the cleaned dataset in `data/cleaned/`

and saves EDA plots in `results/feature\_engineering/`.



\### Step 4: Model Training and Evaluation



```bash

python Src/nextday\_fatigue\_score\_prediction\_Model.py

```



The following regression models are trained and evaluated:



\- Linear Regression implemented from scratch

\- Decision Tree Regressor

\- Random Forest Regressor

\- XGBoost Regressor



Models are evaluated using regression performance metrics

such as MAE, MSE, RMSE and R².



\### Step 5: Model Deployment



XGBoost is selected for deployment based on its predictive

performance.



The application uses the following exported files:



\- `results/model/xgb\_fatigue\_model.json`

\- `results/model/model\_config.json`



The prediction module accepts seven user-provided features

and populates the remaining three features using median

and mode values calculated from the training dataset.



The saved model generates predictions without retraining

the regression models.



\## Project Workflow



Raw Dataset

→ Data Cleaning and Validation

→ Exploratory Data Analysis

→ Model Training

→ Model Evaluation and Comparison

→ XGBoost Selection

→ Model Export

→ Fatigue Prediction

→ User Interface

