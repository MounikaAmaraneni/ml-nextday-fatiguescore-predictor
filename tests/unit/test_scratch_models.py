import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.estimator_checks import parametrize_with_checks

from src.utils.ml_utils.scratch_models import (
    DecisionTreeRegressorScratch,
    LinearRegressionScratch,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, size=(400, 5))
    y = 3 * X[:, 0] - 2 * X[:, 1] + np.sin(X[:, 2]) * 4 + rng.normal(0, 0.5, 400)
    return X, y


# ---------- linear regression ----------


def test_normal_solver_matches_sklearn(data):
    X, y = data
    ours = LinearRegressionScratch().fit(X, y)
    ref = LinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, rtol=1e-8, atol=1e-8)
    assert ours.intercept_ == pytest.approx(ref.intercept_)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), atol=1e-8)


def test_gradient_descent_converges_to_closed_form(data):
    X, y = data
    gd = LinearRegressionScratch(solver="gd", learning_rate=0.1, n_iters=20000).fit(X, y)
    ref = LinearRegression().fit(X, y)
    np.testing.assert_allclose(gd.coef_, ref.coef_, atol=1e-4)
    assert gd.loss_history_[-1] <= gd.loss_history_[0]


def test_unknown_solver_rejected(data):
    with pytest.raises(ValueError, match="solver"):
        LinearRegressionScratch(solver="magic").fit(*data)


# ---------- decision tree ----------


@pytest.mark.parametrize(
    "params",
    [
        {"max_depth": 3},
        {"max_depth": 6, "min_samples_leaf": 5},
        {"max_depth": None, "min_samples_split": 20},
    ],
)
def test_tree_matches_sklearn(data, params):
    """Same greedy squared-error splits as sklearn, so predictions agree on continuous data."""
    X, y = data
    ours = DecisionTreeRegressorScratch(**params).fit(X, y)
    ref = DecisionTreeRegressor(random_state=0, **params).fit(X, y)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), atol=1e-8)
    assert ours.get_depth() == ref.get_depth()
    assert ours.n_leaves_ == ref.get_n_leaves()
    np.testing.assert_allclose(ours.feature_importances_, ref.feature_importances_, atol=1e-8)


def test_tree_respects_min_samples_leaf(data):
    X, y = data
    tree = DecisionTreeRegressorScratch(min_samples_leaf=40).fit(X, y)
    leaf_ids = {round(v, 10) for v in tree.predict(X)}
    assert len(leaf_ids) <= len(X) // 40


def test_constant_target_gives_single_leaf():
    X = np.arange(20, dtype=float).reshape(-1, 1)
    tree = DecisionTreeRegressorScratch().fit(X, np.full(20, 5.0))
    assert tree.n_leaves_ == 1
    assert (tree.predict(X) == 5.0).all()


# ---------- sklearn compatibility ----------


@pytest.mark.parametrize(
    "model", [LinearRegressionScratch(), DecisionTreeRegressorScratch(max_depth=4)]
)
def test_works_with_sklearn_tooling(model, data):
    X, y = data
    assert cross_val_score(clone(model), X, y, cv=3, scoring="r2").mean() > 0.5
    with pytest.raises(Exception):
        model.__class__().predict(X)  # unfitted


def test_randomized_search_tunes_scratch_tree(data):
    X, y = data
    search = RandomizedSearchCV(
        DecisionTreeRegressorScratch(),
        {"max_depth": [2, 4, 8], "min_samples_split": [2, 10]},
        n_iter=4,
        cv=3,
        random_state=0,
    ).fit(X, y)
    assert search.best_params_["max_depth"] in {2, 4, 8}


def test_predict_rejects_wrong_feature_count(data):
    X, y = data
    model = LinearRegressionScratch().fit(X, y)
    with pytest.raises(ValueError):
        model.predict(X[:, :3])


@parametrize_with_checks([LinearRegressionScratch(), DecisionTreeRegressorScratch()])
def test_sklearn_estimator_checks(estimator, check):
    """scikit-learn's own API compliance suite (fit/predict contracts, clone, pickling...)."""
    check(estimator)
