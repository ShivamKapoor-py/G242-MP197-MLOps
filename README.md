G242 -- MP197: Metro Station Crowd Prediction (Kochi)
An end-to-end machine learning and MLOps project for predicting hourly
passenger entries at metro stations in Kochi.

The project covers the machine learning lifecycle: dataset auditing,
data cleaning, feature preprocessing, model training and comparison,
experiment tracking, temporal evaluation, feature-drift monitoring,
retraining decisions, candidate-model validation, API-based inference,
and deployment preparation.
Table of Contents
- Project Overview
- Team
- Objectives
- Repository Structure
- Dataset Description
- Features Used
- Technology Stack
- Workflow
- Setup
- Running the Pipeline
- Model Training and Evaluation
- Feature Drift Monitoring
- Retraining and Candidate
  Validation
- Holdout Predictions
- API, Docker, and Kubernetes
- Testing
- Generated Reports
- Reproducibility and Data
  Practices
- Team and Contribution
  Guidelines
Project Overview
MP197 -- Metro Station Crowd Prediction aims to estimate the number of
passenger entries per hour using operational and environmental
information.

Rather than treating model training as a one-time activity, the project
establishes a repeatable workflow for preparing data, comparing
regression models, tracking experiments, evaluating performance on later
observations, monitoring changes in input features, and managing model
updates.

The prediction target is:
entries_per_hour
The project uses a registered MLflow model with the alias champion to
identify the selected model version used by downstream evaluation and
prediction workflows.
Team
  Role         Details
  Group        G242
Problem ID   MP197 -- Metro Station Crowd
Batch        54
Faculty      Dr. Upasna Joshi
Team Members
  Student ID    Name
  S24CSEU2496   Aarav Chaudhary
S24CSEU0044   Krishna Solanki
S24CSEU0414   Shivam Kapoor
S24CSEU1188   Hardik Garg
Objectives
- Audit the supplied datasets and identify data-quality issues.
- Preserve the original raw datasets.
- Remove duplicate records and standardize categorical values.
- Correct the identified temperature sensor anomaly.
- Build a reusable preprocessing pipeline.
- Train and compare multiple regression algorithms.
- Track parameters, metrics, runs, and model versions using MLflow.
- Evaluate the selected model on later observations.
- Monitor numerical and categorical feature drift.
- Use model performance and drift information to inform retraining
  decisions.
- Train and validate candidate models before promotion.
- Provide a REST API for model inference.
- Prepare the application for Docker and Kubernetes deployment.
- Use automated tests to verify important pipeline and API behavior.
Repository Structure
The main project structure is:
G242_MP197/
│
├── data/
│   ├── raw/
│   │   ├── train.csv
│   │   ├── later.csv
│   │   └── holdout_features.csv
│   │
│   └── processed/
│       ├── train_clean.csv
│       └── cleaning_report.json
│
├── src/
│   ├── data_audit.py
│   │
│   └── mp197/
│       ├── data_cleaning.py
│       ├── preprocessing.py
│       ├── train.py
│       ├── evaluate.py
│       ├── drift.py
│       ├── retraining_decision.py
│       ├── retrain_candidate.py
│       └── api.py
│
├── models/
│   └── champion/
│
├── reports/
│   ├── findings.yaml
│   └── metrics/
│       ├── training_results.json
│       ├── later_evaluation.json
│       ├── drift_report.json
│       ├── retraining_decision.json
│       ├── candidate_validation.json
│       ├── later_predictions.csv
│       └── holdout_prediction_report.json
│
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
│
├── tests/
│   ├── test_pipeline.py
│   └── test_api.py
│
├── Dockerfile
├── requirements.txt
├── README.md
└── .gitignore
Additional generated files, such as mlflow.db and the holdout
prediction CSV, may be created when the relevant workflows are run.
Dataset Description
The project uses three supplied datasets:
  Dataset                             Purpose
  train.csv                         Main dataset used for cleaning,
training, and initial model
evaluation.

  later.csv                         Later observations used for
temporal evaluation and
feature-drift analysis.
holdout_features.csv              Official holdout input data used to
generate final predictions.
The holdout dataset is expected to contain 250 records and must not
contain the target column entries_per_hour.

The original CSV files should remain unchanged. Cleaning and
preprocessing are performed through Python scripts, and processed
outputs are saved separately.
Features Used
The model uses eight input features.
Numerical features
  Feature             Description
  hour              Hour associated with the observation.
nearby_offices    Number of nearby offices.
temp_c            Temperature in degrees Celsius.
rain_mm           Rainfall measurement in millimetres.
feeder_buses      Number of feeder buses.
ticket_price_rs   Ticket price in rupees.
Categorical features
  Feature      Description
  day_type   Type of day: weekday, weekend, or holiday.
line       Metro line associated with the observation.
Target
entries_per_hour
The target represents the hourly passenger entry count that the
regression models learn to predict.
Technology Stack
  Technology                          Purpose
  Python                              Main programming language

  Pandas                              Dataset loading, cleaning, and
manipulation

  NumPy                               Numerical operations

  SciPy                               Statistical testing, including the
KS two-sample test

  Scikit-learn                        Preprocessing, regression models,
metrics, and pipelines

  MLflow                              Experiment tracking and model
registry

  FastAPI                             REST API for model serving

  Pydantic                            API request validation

  Uvicorn                             ASGI server for the API

  Pytest                              Automated testing

  DVC                                 Dataset versioning

  Git                                 Source-code version control

  Docker                              Application containerization
Kubernetes                          Container deployment orchestration
Workflow
The project is organized into the following stages:
1. Dataset audit -- inspect dataset structure, columns, missing
   values, duplicates, and consistency.
2. Data cleaning -- remove exact duplicate rows, normalize
   categories, and correct the identified sensor readings.
3. Feature preprocessing -- one-hot encode categorical features and
   pass numerical features through.
4. Model training -- train and compare Random Forest, Extra Trees,
   and Gradient Boosting regressors.
5. Experiment tracking -- log parameters, metrics, artifacts, and
   dataset identity in MLflow.
6. Model registration -- register trained models and assign the
   champion alias to the selected version.
7. Temporal evaluation -- evaluate the selected model on
   later.csv.
8. Feature-drift monitoring -- compare training and later feature
   distributions using PSI and the KS test.
9. Retraining decision -- combine later model performance and drift
   results to decide whether retraining is recommended.
10. Candidate training and validation -- evaluate a new candidate
    against the existing champion before promotion.
11. Model serving -- expose predictions through a FastAPI REST API.
12. Containerization -- package the application and its dependencies
    using Docker.
13. Deployment configuration -- provide Kubernetes Deployment and
    Service manifests.
Setup
1. Clone the repository
git clone <your-repository-url>
cd G242_MP197
Replace <your-repository-url> with the actual Git repository URL.
2. Create a virtual environment
Windows PowerShell:
python -m venv .venv
.venv\Scripts\Activate.ps1
Windows Command Prompt:
python -m venv .venv
.venv\Scripts\activate
macOS/Linux:
python -m venv .venv
source .venv/bin/activate
3. Install dependencies
pip install -r requirements.txt
If the project dependencies have not yet been added to
requirements.txt, install the packages required by the relevant
modules before running them.
4. Check the dataset files
Confirm that the supplied files are present:
data/raw/train.csv
data/raw/later.csv
data/raw/holdout_features.csv
Do not edit or resave the original files manually.
Running the Pipeline
Run commands from the project root directory so that the relative data
and report paths resolve correctly.
1. Dataset audit
The audit script checks the supplied datasets for structural and
data-quality issues.
python src/data_audit.py --train data/raw/train.csv --later data/raw/later.csv --holdout data/raw/holdout_features.csv
Review the output and record the findings in:
reports/findings.yaml
2. Data cleaning
Run the cleaning module:
python -m src.mp197.data_cleaning
The cleaning workflow:
- Removes exact duplicate rows.
- Normalizes day_type and line values.
- Identifies the known stuck temperature readings.
- Replaces affected readings using the median temperature for the
  corresponding metro line.
- Checks for remaining duplicates and missing values.
- Validates the expected number of corrected readings.
The cleaned dataset and report are saved under:
data/processed/
├── train_clean.csv
└── cleaning_report.json
The cleaning code validates the expected dataset conditions, including
55 duplicate rows removed and 117 affected sensor readings corrected
after deduplication.
3. Model training
python -m src.mp197.train
The training workflow:
- Loads the cleaned training data.
- Splits the data into training and testing subsets.
- Builds a preprocessing and regression pipeline for each algorithm.
- Trains three regression models.
- Calculates MAE, RMSE, and R².
- Logs parameters and metrics to MLflow.
- Registers the trained models.
- Selects the model with the lowest MAE.
- Assigns the champion alias to the selected model version.
The training configuration uses an 80:20 train-test split and a fixed
random state of 42.
4. Evaluate the champion model on later data
python -m src.mp197.evaluate
This workflow loads the registered champion model, normalizes the later
dataset's categories, generates predictions, and calculates:
- MAE
- RMSE
- R²
It also saves row-level actual values, predicted values, and absolute
errors.
5. Run feature-drift analysis
python -m src.mp197.drift
The drift workflow compares the cleaned training dataset with the later
dataset.

It uses:
- Population Stability Index (PSI) for numerical and categorical
  features.
- Kolmogorov--Smirnov (KS) two-sample test for numerical features.
The PSI severity thresholds used in the project are:

  PSI                  Interpretation
  Below 0.10           Low drift
0.10 to below 0.20   Moderate drift
0.20 or higher       High drift

The results are saved in reports/metrics/drift_report.json.
6. Retraining decision and candidate validation
The project includes separate modules for retraining decisions and
candidate-model validation:
src/mp197/retraining_decision.py
src/mp197/retrain_candidate.py
The documented retraining rule recommends retraining when both
conditions are satisfied:
1. Later-dataset MAE is at least 1.5 times the original test MAE.
2. At least one feature has high PSI drift.
A recommendation does not automatically replace the champion. A
candidate model must be trained and validated against the existing
champion before promotion.

Run these modules using the project's configured workflow and input
requirements.
Model Training and Evaluation
Models compared
  Model                               Configuration
  Random Forest Regressor             300 estimators

  Extra Trees Regressor               300 estimators
Gradient Boosting Regressor         150 estimators, learning rate 0.05,
maximum depth 3
Evaluation metrics
Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted
passenger entries. Lower values indicate smaller average errors.

Root Mean Squared Error (RMSE)

Measures prediction error while penalizing larger errors more heavily.
Lower values are better.

R² Score

Measures how much variation in the target is explained by the model. A
higher value generally indicates a better fit.

The initial champion is selected using the lowest test-set MAE.
MLflow tracking
The project uses the following MLflow configuration:
Tracking URI: sqlite:///mlflow.db
Experiment: MP197_Metro_Crowd_Prediction
Registered model: MP197MetroCrowdRegressor
Model alias: champion
MLflow records model parameters, evaluation metrics, run information,
model artifacts, and the SHA256 hash of the original training dataset.

The champion alias identifies the selected registered model version
for downstream workflows.
Feature Drift Monitoring
Feature drift occurs when the distribution of input data changes over
time.

The project compares the training dataset against later.csv.
Population Stability Index
PSI measures the difference between expected and actual feature
distributions using the following formula:
PSI = Σ (Actual % - Expected %) × ln(Actual % / Expected %)
For numerical features, the project uses quantile-based bins calculated
from training data. For categorical features, it compares the
proportions of categories across both datasets.
Kolmogorov--Smirnov test
The two-sample KS test compares numerical distributions using their
empirical cumulative distribution functions.

The project records the KS statistic and p-value. A p-value below 0.05
is flagged as statistically significant evidence of a distribution
difference.

PSI severity and KS significance are monitoring indicators; neither
alone proves that model prediction performance has deteriorated.
Holdout Predictions
The holdout prediction workflow uses the registered champion model to
generate predictions for the official holdout dataset.

The expected input file is:
data/raw/holdout_features.csv
The workflow validates:
- The expected 250 input records.
- Required columns and feature order.
- Missing values and duplicate record IDs.
- Absence of the target column in the holdout input.
- Prediction count and finite prediction values.
- Non-negative final predictions.
Negative raw predictions are clipped to zero before the final output is
saved.

Expected output locations:
predictions/holdout_predictions.csv
reports/metrics/holdout_prediction_report.json
The prediction CSV contains:
record_id,prediction
The JSON report records model information, prediction statistics, and
validation results.
API, Docker, and Kubernetes
FastAPI model serving
The project includes a FastAPI application for serving model
predictions.

The documented endpoints are:

  Method   Endpoint     Purpose
  GET      /health    Check API health
POST     /predict   Generate hourly passenger-entry predictions

Pydantic is used to validate incoming request data. The API also
provides interactive documentation through Swagger UI.

The exact request schema and API startup command should be taken from
the current src/mp197/api.py implementation.
Docker
Build the application image:
docker build -t mp197-api:1.0 .
Run the container:
docker run -p 8000:8000 mp197-api:1.0
When the API is running, the documented local addresses are:
http://localhost:8000
http://localhost:8000/docs
Kubernetes
The project includes Kubernetes configuration under:
k8s/
├── deployment.yaml
└── service.yaml
The deployment configuration described for the project includes multiple
replicas, startup/readiness/liveness probes, and CPU and memory resource
requests and limits.

The Service configuration exposes the API within the Kubernetes cluster.
Testing
Automated tests are provided using Pytest.

Run the test suite from the project root:
pytest
The documented test coverage includes:
- Training data cleaning and duplicate removal.
- Category normalization.
- Preprocessor output shape.
- Model training and prediction pipeline.
- API health checks.
- Valid prediction requests.
- Invalid input validation.
- Rejection of unexpected input fields.
Some dataset-dependent tests use pytest.mark.skipif and are skipped
when the full training dataset is unavailable in the test environment.
Generated Reports
The main generated reports are stored under reports/metrics/.
  File                                Purpose
  training_results.json             Model comparison, metrics, run IDs,
and selected model.

  later_evaluation.json             Champion model performance on later
data.

  later_predictions.csv             Actual values, predicted values,
and absolute errors for later
records.

  drift_report.json                 Feature-wise PSI and KS drift
results.

  retraining_decision.json          Retraining recommendation and
supporting conditions.

  candidate_validation.json         Candidate-versus-champion
validation results.
holdout_prediction_report.json    Holdout prediction statistics and
validation results.
The holdout prediction CSV is saved separately under predictions/.
Reproducibility and Data Practices
- Keep original raw datasets unchanged.
- Perform cleaning through scripts rather than manually editing source
  CSV files.
- Use the shared preprocessing function for consistent training and
  inference transformations.
- Use fixed random states where configured.
- Track model parameters and metrics in MLflow.
- Record the raw training dataset SHA256 hash with training runs.
- Keep generated reports so that model decisions can be reviewed.
- Validate candidate models before changing the champion alias.
- Keep credentials, local databases, virtual environments, and other
  generated artifacts out of source control where appropriate.
Git and DVC
Initialize Git and DVC if they have not already been initialized:
git init
dvc init
Track the raw datasets with DVC:
dvc add data/raw/train.csv data/raw/later.csv
Commit the resulting DVC metadata and project changes:
git add .
git commit -m "Initialize project and track raw datasets"
Use meaningful commits as the project develops. Keep large datasets out
of ordinary Git history when they are managed through DVC.
Team and Contribution Guidelines
- Preserve the original supplied datasets.
- Do not share the group's datasets or project code with other groups.
- Maintain reproducibility and traceability.
- Use meaningful Git commit messages.
- Ensure all four team members are collaborators on the project
  repository.
- Each team member should contribute through their own GitHub account.
- Every team member should understand the workflow and be able to
  explain the code during the project viva.
Conclusion
The G242 MP197 Metro Station Crowd Prediction project demonstrates an
end-to-end machine learning and MLOps workflow.

It brings together data auditing, data cleaning, preprocessing,
regression-model comparison, experiment tracking, temporal evaluation,
feature-drift monitoring, retraining decisions, candidate validation,
API-based inference, containerization, and deployment configuration.

The central focus is on building a reproducible and maintainable machine
learning workflow in which model updates are monitored and validated
rather than performed automatically without evidence.
