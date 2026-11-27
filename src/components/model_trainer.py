import json
import sys
from pathlib import Path

# import dagshub
import mlflow
import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from xgboost import XGBRegressor

from src.constants.training_pipeline import (
    MODEL_TRAINER_CV_FOLDS,
    MODEL_TRAINER_N_ITER,
    SCHEMA_FILE_PATH,
)
from src.core.config import get_settings
from src.entity.artifact_entity import (
    DataTransformationArtifact,
    ModelTrainerArtifact,
    RegressionMetricArtifact,
)
from src.entity.config_entity import ModelTrainerConfig
from src.exception.exceptions import FatiguePredictionException
from src.logging.logger import logger
from src.utils.main_utils.utils import (
    evaluate_models,
    load_numpy_array_data,
    load_object,
    read_yaml_file,
    save_object,
)
from src.utils.ml_utils.estimator import FatigueModel
from src.utils.ml_utils.model_report import build_model_report
from src.utils.ml_utils.regression_metric import get_regression_score
from src.utils.ml_utils.scratch_models import (
    DecisionTreeRegressorScratch,
    LinearRegressionScratch,
)

settings = get_settings()
# Without DagsHub settings MLflow logs to a local ./mlruns folder instead.
# if settings.dagshub_repo_owner and settings.dagshub_repo_name:
#     dagshub.init(
#         repo_owner=settings.dagshub_repo_owner, repo_name=settings.dagshub_repo_name, mlflow=True
#     )


class ModelTrainer:
    def __init__(
        self,
        model_trainer_config: ModelTrainerConfig,
        data_transformation_artifact: DataTransformationArtifact,
    ):
        try:
            self.model_trainer_config = model_trainer_config
            self.data_transformation_artifact = data_transformation_artifact

        except Exception as e:
            raise FatiguePredictionException(e, sys)

    def track_mlflow(self, best_model, best_model_name: str, reg_metric: RegressionMetricArtifact):
        """Log metrics and ONLY the winning model, using the MLflow flavor
        that matches its type (xgboost vs scikit-learn)."""
        with mlflow.start_run():
            mlflow.log_param("best_model", best_model_name)
            mlflow.log_metric("mae", reg_metric.mae)
            mlflow.log_metric("rmse", reg_metric.rmse)
            mlflow.log_metric("r2_score", reg_metric.r2_score)

            if isinstance(best_model, XGBRegressor):
                mlflow.xgboost.log_model(
                    xgb_model=best_model,
                    name="model",
                    model_format="json",
                    registered_model_name="production_model",
                )
            else:
                # skops (MLflow default) rejects tree models; we trained this model
                # ourselves and already pickle it with joblib, so cloudpickle is fine.
                mlflow.sklearn.log_model(
                    sk_model=best_model,
                    name="model",
                    serialization_format="cloudpickle",
                    registered_model_name="production_model",
                )

    def train_model(
        self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray
    ):
        models = {
            "Random Forest": RandomForestRegressor(random_state=42, n_jobs=-1),
            "XGBoost Regressor": XGBRegressor(random_state=42),
            "Decision Tree": DecisionTreeRegressorScratch(),  # from scratch, sklearn API
            "Gradient Boosting": GradientBoostingRegressor(random_state=42),
            "Linear Regression": LinearRegressionScratch(),  # from scratch, sklearn API
            "Adaboost": AdaBoostRegressor(random_state=42),
        }

        # Wide search spaces: MODEL_TRAINER_N_ITER random samples per model. Boosting uses low
        # learning rates, many trees and subsampling, which fit this data best (notebook 04).
        param_distribs = {
            "Decision Tree": {
                "max_depth": randint(3, 20),
                "min_samples_split": randint(2, 40),
                "min_samples_leaf": randint(1, 20),
            },
            "Random Forest": {
                "n_estimators": randint(100, 300),
                "max_depth": [None, 10, 20],
                "min_samples_split": randint(2, 10),
                "min_samples_leaf": randint(1, 10),
            },
            "Gradient Boosting": {
                "n_estimators": randint(200, 600),
                "learning_rate": loguniform(1e-2, 1e-1),
                "max_depth": randint(2, 6),
                "subsample": uniform(0.6, 0.4),  # U[0.6, 1.0]
                "min_samples_leaf": randint(1, 30),
            },
            "Linear Regression": {},  # nothing to tune
            "Adaboost": {
                "n_estimators": randint(50, 150),
                "learning_rate": loguniform(1e-2, 1),
            },
            "XGBoost Regressor": {
                "n_estimators": randint(300, 900),
                "learning_rate": loguniform(1e-2, 1e-1),
                "max_depth": randint(2, 7),
                "min_child_weight": randint(1, 20),
                "subsample": uniform(0.6, 0.4),  # U[0.6, 1.0]
                "colsample_bytree": uniform(0.6, 0.4),  # U[0.6, 1.0]
                "reg_lambda": loguniform(0.1, 20),
            },
        }

        model_report: dict = evaluate_models(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            models=models,
            params=param_distribs,
            n_iter=MODEL_TRAINER_N_ITER,
            cv=MODEL_TRAINER_CV_FOLDS,
        )

        best_model_name = max(model_report, key=model_report.get)
        logger.info(f"Best Model: {best_model_name} | R2: {model_report[best_model_name]:.4f}")

        best_model = models[best_model_name]
        y_train_pred = best_model.predict(X_train)
        y_test_pred = best_model.predict(X_test)

        regression_train_metric = get_regression_score(y_true=y_train, y_pred=y_train_pred)

        regression_test_metric = get_regression_score(y_true=y_test, y_pred=y_test_pred)

        expected = self.model_trainer_config.expected_score
        if regression_test_metric.r2_score < expected:
            raise ValueError(
                f"Best model test R2 {regression_test_metric.r2_score:.4f} < expected {expected}"
            )
        gap = regression_train_metric.r2_score - regression_test_metric.r2_score
        if abs(gap) > self.model_trainer_config.overfitting_underfitting_threshold:
            logger.warning(f"Train/test R2 gap {gap:.4f} exceeds threshold: possible over/underfit")

        # track the experiments with mlflow
        self.track_mlflow(best_model, best_model_name, regression_test_metric)

        preprocessor = load_object(
            file_path=self.data_transformation_artifact.transformed_object_file_path
        )
        fatigue_model = FatigueModel(preprocessor=preprocessor, model=best_model)
        save_object(file_path=self.model_trainer_config.trained_model_file_path, obj=fatigue_model)

        final_model_path = Path("final_models")
        final_model_path.mkdir(parents=True, exist_ok=True)
        save_object(final_model_path / "model.pkl", best_model)

        # facts for the UI (GET /model/info): comparison table, metrics, typical values
        report = build_model_report(
            model_name=best_model_name,
            test_r2_by_model=model_report,
            train_metric=regression_train_metric,
            test_metric=regression_test_metric,
            best_model=best_model,
            X_train=X_train,
            columns=read_yaml_file(SCHEMA_FILE_PATH)["ui_columns"],
            n_test=len(y_test),
        )
        (final_model_path / "metrics.json").write_text(json.dumps(report, indent=2))

        model_trainer_artifact = ModelTrainerArtifact(
            trained_model_file_path=self.model_trainer_config.trained_model_file_path,
            trained_metric_artifact=regression_train_metric,
            test_metric_artifact=regression_test_metric,
        )

        logger.info(f"Model trainer artifact: {model_trainer_artifact}")

        return model_trainer_artifact

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        try:
            train_file_path = self.data_transformation_artifact.transformed_train_file_path
            test_file_path = self.data_transformation_artifact.transformed_test_file_path

            train_arr = load_numpy_array_data(train_file_path)
            test_arr = load_numpy_array_data(test_file_path)

            X_train, y_train, X_test, y_test = (
                train_arr[:, :-1],
                train_arr[:, -1],
                test_arr[:, :-1],
                test_arr[:, -1],
            )

            model_trainer_artifact = self.train_model(
                X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
            )

            return model_trainer_artifact

        except Exception as e:
            raise FatiguePredictionException(e, sys)
