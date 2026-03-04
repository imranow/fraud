# Fraud Detection Model — Deployment & Operations Write-Up

## How would you deploy this model as a scalable service in Azure?

The deployment architecture uses **KServe on Azure Kubernetes Service (AKS)** for model serving, with **ZenML** orchestrating the training pipeline via an Azure stack.

**Serving layer (KServe on AKS):**
- KServe provides a standardised inference protocol (V2/Open Inference Protocol), autoscaling (including scale-to-zero during off-hours), and canary rollouts for safe model updates.
- The trained LightGBM model is serialised and stored in Azure Blob Storage. KServe pulls the model artifact at startup.
- A preprocessing transformer container (custom Docker image) handles feature engineering and encoding, so the serving endpoint accepts raw claim JSON and returns fraud probabilities.
- Horizontal Pod Autoscaler scales inference pods based on CPU utilisation and request concurrency.

**Training pipeline (ZenML + Azure):**
- ZenML orchestrates the training pipeline on Azure ML Compute or AKS. The pipeline steps (data ingestion, preprocessing, Optuna optimisation, evaluation, export) run as containerised steps.
- MLflow tracks all experiments, with the tracking server backed by Azure SQL and artifact store on Azure Blob Storage.
- Model artifacts are versioned and registered in MLflow Model Registry before promotion to KServe.

**CI/CD:**
- GitHub Actions triggers the training pipeline on data updates or code changes.
- Model promotion from staging to production requires passing evaluation gates (minimum PR-AUC threshold on a holdout set).

## What monitoring and retraining strategy would you recommend?

**Monitoring with Evidently:**
- **Data drift detection:** Evidently compares incoming claim distributions against training data baselines. Monitored features include `claim_amount`, `days_to_report`, `claim_type` distribution, and `region` distribution.
- **Prediction drift:** Track the distribution of fraud probabilities over time. A shift indicates the model's behaviour is changing relative to the data it sees.
- **Model performance:** When ground truth labels become available (after claims are investigated), compute live PR-AUC and F1 against the training benchmark.
- **Alerting:** Evidently drift reports are generated on a daily batch schedule. Alerts fire to Azure Monitor / PagerDuty when drift exceeds statistical thresholds (e.g., p-value < 0.05 on Kolmogorov-Smirnov test for numeric features).

**Retraining strategy:**
- **Scheduled retraining:** Monthly retraining with the latest labelled data via ZenML scheduled pipelines.
- **Drift-triggered retraining:** When Evidently detects significant feature or prediction drift, automatically trigger the ZenML training pipeline.
- **Champion-challenger evaluation:** New models are compared against the production model on a holdout set. Only promoted if PR-AUC improves or holds steady.
- **Data versioning:** Training datasets are versioned (e.g., via DVC or ZenML artifact store) to ensure reproducibility.

## What would you do differently with more time or data?

- **More data:** With a larger dataset, I would explore deep learning approaches (e.g., a small neural network with entity embeddings for categoricals) and ensemble methods (stacking LR + LightGBM + XGBoost).
- **Feature engineering:** Incorporate temporal patterns (claim frequency over rolling windows), policyholder-level aggregations, and external data (e.g., postcode-level fraud rates, weather data for property damage claims).
- **Explainability:** Add SHAP values for per-prediction explanations, enabling claims handlers to understand why a claim was flagged. This builds trust and supports regulatory requirements.
- **Threshold optimisation:** Tune the fraud probability threshold based on the business cost matrix (cost of investigating a false positive vs. cost of missing a fraud case) rather than using a fixed 0.5.
- **API layer:** Build a FastAPI service wrapping the predictor, with request validation (Pydantic), rate limiting, authentication, and OpenAPI documentation.
- **A/B testing:** Implement A/B testing infrastructure to compare model versions on live traffic before full rollout.
- **Graph features:** If relational data is available (e.g., shared addresses, phone numbers, or brokers across policyholders), graph-based features or GNN approaches could capture fraud rings.
