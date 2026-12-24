
import mlflow

mlflow.set_experiment("Real Estate Investment Advisor")

with mlflow.start_run(run_name="Classification_Model"):
    mlflow.log_param("model", "Random Forest Classifier")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 15)

    mlflow.log_metric("accuracy", 0.7078)
    mlflow.log_metric("f1_score", 0.7056)

    mlflow.log_artifact("models/classification_model.pkl")

with mlflow.start_run(run_name="Regression_Model"):
    mlflow.log_param("model", "Random Forest Regressor")
    mlflow.log_param("n_estimators", 80)
    mlflow.log_param("max_depth", 18)

    mlflow.log_metric("mae", 121.45)
    mlflow.log_metric("rmse", 140.2)
    mlflow.log_metric("r2_score", -0.0012)

    mlflow.log_artifact("models/regression_model.pkl")

print("MLflow tracking completed successfully!")
