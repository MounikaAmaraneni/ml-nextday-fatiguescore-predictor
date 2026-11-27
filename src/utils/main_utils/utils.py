import os
import sys
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.metrics import r2_score
from sklearn.model_selection import RandomizedSearchCV

from src.exception.exceptions import FatiguePredictionException
from src.logging.logger import logger


def read_yaml_file(file_path: Path) -> dict:
    try:
        with open(file_path, "rb") as yaml_file:
            return yaml.safe_load(yaml_file)
    except Exception as e:
        raise FatiguePredictionException(e, sys) from e


def write_yaml_file(
    file_path: Path,
    content: object,
    replace: bool = True,
) -> None:
    """Write `content` as YAML. Creates parent dirs; overwrites when replace=True."""
    try:
        file_path = Path(file_path)
        if file_path.exists() and not replace:
            return
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w") as file:
            yaml.dump(content, file)

    except Exception as e:
        raise FatiguePredictionException(e, sys) from e


def save_numpy_array_data(file_path: Path, array: np.ndarray):
    """Save numpy array data to file
    file_path: str location of the file,
    array: np.array to save"""
    try:
        dir_path = Path(file_path).parent
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            np.save(file_obj, array)
    except Exception as e:
        raise FatiguePredictionException(e, sys) from e


def load_numpy_array_data(file_path: Path) -> np.ndarray:
    """
    load numpy array data from file
    file_path: str location of file to load
    return: np.array data loaded
    """
    try:
        with open(file_path, "rb") as file_obj:
            return np.load(file_obj)
    except Exception as e:
        raise FatiguePredictionException(e, sys) from e


def save_object(file_path: Path, obj: object) -> None:
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file_obj:
            joblib.dump(obj, file_obj)

    except Exception as e:
        raise FatiguePredictionException(e, sys) from e


def load_object(file_path: Path) -> object:
    try:
        if not Path(file_path).exists():
            raise FileNotFoundError(f"The file: {file_path} does not exist")
        with open(file_path, "rb") as file_obj:
            return joblib.load(file_obj)
    except Exception as e:
        raise FatiguePredictionException(e, sys) from e


def evaluate_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    models: dict,
    params: dict,
    n_iter: int = 5,
    cv: int = 3,
) -> dict:
    """Performs random search hyperparameter tuning on various
    models. The models are then trained and evaluated, we will
    return dict containing each model's test R2 score"""
    try:
        report = dict()

        for key in models.keys():
            model = models[key]
            param = params[key]

            if param:
                rnd_search = RandomizedSearchCV(
                    model,
                    param_distributions=param,
                    n_iter=n_iter,  # random combos sampled per model
                    cv=cv,
                    scoring="r2",
                    n_jobs=-1,
                    random_state=42,
                )
                rnd_search.fit(X_train, y_train)
                model.set_params(**rnd_search.best_params_)

            model.fit(X_train, y_train)

            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)

            train_model_score = r2_score(y_train, y_train_pred)
            test_model_score = r2_score(y_test, y_test_pred)
            logger.info(f"{key}: train R2={train_model_score:.4f} | test R2={test_model_score:.4f}")
            report[key] = test_model_score

        return report

    except Exception as e:
        raise FatiguePredictionException(e, sys)
