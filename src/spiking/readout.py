import time
import numpy as np


class BalancedRidgeReadout:
    """Multi-class linear ridge classifier with closed-form balanced class weighting."""

    def __init__(self, alpha=10.0):
        self.alpha = float(alpha)
        self.mean_ = None
        self.std_ = None
        self.coef_ = None
        self.intercept_ = None
        self.n_classes_ = 6

    def fit(self, X, y):
        N, D = X.shape
        classes = np.unique(y)
        K = len(classes)
        self.n_classes_ = K

        # Standardize features
        self.mean_ = X.mean(axis=0, keepdims=True).astype(np.float32)
        self.std_ = (X.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
        Xs = ((X - self.mean_) / self.std_).astype(np.float64)

        # Augment with bias column for intercept
        X_aug = np.hstack([Xs, np.ones((N, 1), dtype=np.float64)])

        # Targets in {-1, +1}
        Y = np.full((N, K), -1.0, dtype=np.float64)
        for idx, c in enumerate(classes):
            Y[y == c, idx] = 1.0

        # Inverse frequency weighting to balance classes
        counts = np.bincount(y, minlength=K).astype(np.float64)
        class_weights = N / (K * np.maximum(counts, 1.0))
        sample_weights = class_weights[y]

        # Normal equations: (X^T W X + alpha I) W_full = X^T W Y
        WX = X_aug * sample_weights[:, None]
        A = X_aug.T @ WX
        reg = np.eye(D + 1, dtype=np.float64) * self.alpha
        reg[-1, -1] = 0.0  # Do not penalize intercept
        B_mat = WX.T @ Y

        W_full = np.linalg.solve(A + reg, B_mat).astype(np.float32)
        self.coef_ = W_full[:-1, :]
        self.intercept_ = W_full[-1:, :]
        return self

    def decision_function(self, X):
        Xs = (X - self.mean_) / self.std_
        return Xs @ self.coef_ + self.intercept_

    def predict(self, X):
        scores = self.decision_function(X)
        return np.argmax(scores, axis=1).astype(np.int64)


class SpikingReservoirClassifier:
    """End-to-end classifier pairing a spiking reservoir with a linear ridge readout."""

    def __init__(self, reservoir, readout_alpha=10.0):
        self.reservoir = reservoir
        self.readout_alpha = float(readout_alpha)
        self.clf = BalancedRidgeReadout(alpha=self.readout_alpha)
        self.train_time_sec = 0.0
        self.train_reservoir_output = None

    def fit(self, X_train, y_train):
        t0 = time.perf_counter()
        res_out = self.reservoir.run(X_train, return_traces=False)
        self.clf.fit(res_out.features, y_train)
        self.train_time_sec = time.perf_counter() - t0
        self.train_reservoir_output = res_out
        return self

    def predict(self, X_eval):
        res_out = self.reservoir.run(X_eval, return_traces=False)
        return self.clf.predict(res_out.features)

    def predict_and_measure(self, X_eval, return_traces=False):
        t0 = time.perf_counter()
        res_out = self.reservoir.run(X_eval, return_traces=return_traces)
        preds = self.clf.predict(res_out.features)
        total_eval_sec = time.perf_counter() - t0
        return preds, res_out, total_eval_sec

    @property
    def model_size_bytes(self):
        res_bytes = (
            self.reservoir.W_in.nbytes
            + self.reservoir.W_rec.nbytes
            + self.reservoir.tau_m.nbytes
            + self.reservoir.bias.nbytes
        )
        readout_bytes = self.clf.coef_.nbytes + self.clf.intercept_.nbytes
        return int(res_bytes + readout_bytes)
