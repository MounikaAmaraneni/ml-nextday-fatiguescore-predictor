"""Linear regression and a regression tree written from scratch with NumPy.

Both follow the scikit-learn estimator API (BaseEstimator + RegressorMixin), so they work
inside RandomizedSearchCV, Pipeline, cross_val_score and clone() like any sklearn model.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class LinearRegressionScratch(RegressorMixin, BaseEstimator):
    """Ordinary least squares: y_hat = X @ coef_ + intercept_.

    solver="normal": closed-form least squares (np.linalg.lstsq, stable for collinear X).
    solver="gd":     batch gradient descent on the MSE, with features standardised internally
                     so one learning rate suits every column. `loss_history_` records the MSE.
    """

    def __init__(self, solver="normal", learning_rate=0.05, n_iters=5000, tol=1e-10):
        self.solver = solver
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.tol = tol

    def fit(self, X, y):
        X, y = validate_data(self, X, y, y_numeric=True)
        X = X.astype(float)
        y = y.astype(float)

        if self.solver == "normal":
            Xb = np.c_[np.ones(len(X)), X]
            theta, *_ = np.linalg.lstsq(Xb, y, rcond=None)
            self.intercept_, self.coef_ = float(theta[0]), theta[1:]
            self.loss_history_ = [float(np.mean((Xb @ theta - y) ** 2))]
        elif self.solver == "gd":
            self._fit_gd(X, y)
        else:
            raise ValueError(f"solver must be 'normal' or 'gd', got {self.solver!r}")
        return self

    def _fit_gd(self, X, y):
        mean, std = X.mean(axis=0), X.std(axis=0)
        std[std == 0] = 1.0  # constant column: leave it unscaled
        Xs = (X - mean) / std
        n, d = Xs.shape
        w, b = np.zeros(d), float(y.mean())
        history = []
        for _ in range(self.n_iters):
            error = Xs @ w + b - y
            loss = float(np.mean(error**2))
            if history and abs(history[-1] - loss) < self.tol:
                history.append(loss)
                break
            history.append(loss)
            w -= self.learning_rate * (2 / n) * (Xs.T @ error)
            b -= self.learning_rate * (2 / n) * error.sum()
        # undo the scaling so coef_ / intercept_ refer to the original features
        self.coef_ = w / std
        self.intercept_ = float(b - np.sum(w * mean / std))
        self.loss_history_ = history

    def predict(self, X):
        check_is_fitted(self, "coef_")
        X = validate_data(self, X, reset=False)
        return X.astype(float) @ self.coef_ + self.intercept_


class DecisionTreeRegressorScratch(RegressorMixin, BaseEstimator):
    """CART regression tree, squared-error criterion, built depth-first.

    At each node every feature is sorted once and the best threshold is found with
    cumulative sums: SSE(left) + SSE(right) for all split points in O(n) after sorting.
    Thresholds are midpoints between neighbouring distinct values (as in sklearn).
    """

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        X, y = validate_data(self, X, y, y_numeric=True)
        X = X.astype(float)
        y = y.astype(float)
        if self.min_samples_leaf < 1 or self.min_samples_split < 2:
            raise ValueError("min_samples_leaf must be >= 1 and min_samples_split >= 2")

        # flat node arrays: feature (-1 = leaf), threshold, left child, right child, value
        self._feature, self._threshold, self._left, self._right, self._value = [], [], [], [], []
        self._importance = np.zeros(X.shape[1])
        self._build(X, y, depth=0)

        self.tree_feature_ = np.array(self._feature)
        self.tree_threshold_ = np.array(self._threshold)
        self.tree_left_ = np.array(self._left)
        self.tree_right_ = np.array(self._right)
        self.tree_value_ = np.array(self._value)
        total = self._importance.sum()
        self.feature_importances_ = self._importance / total if total > 0 else self._importance
        self.n_leaves_ = int(np.sum(self.tree_feature_ == -1))
        del self._feature, self._threshold, self._left, self._right, self._value, self._importance
        return self

    def _new_node(self, value):
        self._feature.append(-1)
        self._threshold.append(np.nan)
        self._left.append(-1)
        self._right.append(-1)
        self._value.append(value)
        return len(self._value) - 1

    def _best_split(self, X, y):
        """Return (feature, threshold, sse_gain) of the best split, or None."""
        n = len(y)
        leaf = self.min_samples_leaf
        parent_sse = float(np.sum((y - y.mean()) ** 2))
        best = None
        best_sse = parent_sse
        for j in range(X.shape[1]):
            order = np.argsort(X[:, j], kind="stable")
            xs, ys = X[order, j], y[order]
            csum, csum2 = np.cumsum(ys), np.cumsum(ys**2)
            # split after position i (left = [0..i], right = [i+1..n-1])
            i = np.arange(leaf - 1, n - leaf)
            if i.size == 0:
                continue
            valid = xs[i] < xs[i + 1]  # cannot split between equal values
            if not valid.any():
                continue
            i = i[valid]
            n_left = i + 1
            n_right = n - n_left
            sum_left, sum2_left = csum[i], csum2[i]
            sum_right, sum2_right = csum[-1] - sum_left, csum2[-1] - sum2_left
            sse = (sum2_left - sum_left**2 / n_left) + (sum2_right - sum_right**2 / n_right)
            k = int(np.argmin(sse))
            if sse[k] < best_sse - 1e-12:
                best_sse = float(sse[k])
                best = (j, (xs[i[k]] + xs[i[k] + 1]) / 2.0)
        if best is None:
            return None
        return best[0], best[1], parent_sse - best_sse

    def _build(self, X, y, depth):
        node = self._new_node(float(y.mean()))
        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or len(y) < self.min_samples_split
            or len(y) < 2 * self.min_samples_leaf
            or np.all(y == y[0])
        ):
            return node

        split = self._best_split(X, y)
        if split is None:
            return node
        feature, threshold, gain = split
        mask = X[:, feature] <= threshold
        self._importance[feature] += gain

        self._feature[node] = feature
        self._threshold[node] = threshold
        self._left[node] = self._build(X[mask], y[mask], depth + 1)
        self._right[node] = self._build(X[~mask], y[~mask], depth + 1)
        return node

    def predict(self, X):
        check_is_fitted(self, "tree_value_")
        X = validate_data(self, X, reset=False).astype(float)
        nodes = np.zeros(len(X), dtype=int)
        # walk all rows down the tree together, one level per iteration
        active = self.tree_feature_[nodes] != -1
        while active.any():
            idx = np.where(active)[0]
            cur = nodes[idx]
            go_left = X[idx, self.tree_feature_[cur]] <= self.tree_threshold_[cur]
            nodes[idx] = np.where(go_left, self.tree_left_[cur], self.tree_right_[cur])
            active = self.tree_feature_[nodes] != -1
        return self.tree_value_[nodes]

    def get_depth(self) -> int:
        check_is_fitted(self, "tree_value_")
        depth = np.zeros(len(self.tree_value_), dtype=int)
        for node, (left, right) in enumerate(zip(self.tree_left_, self.tree_right_)):
            if left != -1:  # children are always created after their parent
                depth[left] = depth[right] = depth[node] + 1
        return int(depth.max())
