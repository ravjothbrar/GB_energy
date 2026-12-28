"""The models. All of them see exactly the same inputs."""
import numpy as np
import torch
import xgboost as xgb
from torch import nn

torch.set_num_threads(1)  # run.py trains several models side by side instead
MAX_EPOCHS, PATIENCE = 60, 8


def naive(X, target, days):
    return X[f"x_{target}_lag{days}d"].to_numpy()


# ---------- XGBoost: one model per target, or one model for all targets ----------
def sample_trees(rng):
    return dict(max_depth=int(rng.choice([3, 5, 7])), learning_rate=float(rng.choice([0.03, 0.05, 0.1])),
                min_child_weight=int(rng.choice([1, 20, 100])), subsample=float(rng.choice([0.7, 1.0])))


class Trees:
    """Boosted trees. With several targets, every tree predicts all of them at once."""

    def __init__(self, cfg, targets, seed):
        self.cfg, self.targets, self.seed = cfg, list(targets), seed

    def _known(self, X, Y):
        Y = (Y[self.targets] - self.y_mean) / self.y_std
        ok = Y.notna().all(axis=1)
        return X[ok], Y[ok]

    def fit(self, X, Y, X_stop=None, Y_stop=None, rounds=1500):
        self.y_mean, self.y_std = Y[self.targets].mean(), Y[self.targets].std()
        stop = X_stop is not None
        self.model = xgb.XGBRegressor(
            objective="reg:absoluteerror", eval_metric="mae", n_estimators=rounds, n_jobs=1, random_state=self.seed,
            multi_strategy="multi_output_tree" if len(self.targets) > 1 else "one_output_per_tree",
            early_stopping_rounds=50 if stop else None, **self.cfg)
        self.model.fit(*self._known(X, Y), eval_set=[self._known(X_stop, Y_stop)] if stop else None, verbose=False)
        return self

    def predict(self, X):
        p = self.model.predict(X).reshape(len(X), -1)
        return p * self.y_std.to_numpy() + self.y_mean.to_numpy()

    def score(self, X, Y):
        return float(((Y[self.targets] - self.predict(X)).abs().mean() / self.y_std).mean())


# ---------- Neural net: one trunk, then one output per target ----------
def sample_net(rng):
    return dict(width=int(rng.choice([64, 128, 256])), layers=int(rng.choice([2, 3])),
                lr=float(rng.choice([3e-4, 1e-3, 3e-3])), dropout=float(rng.choice([0, 0.1, 0.3])),
                weight_decay=float(rng.choice([1e-4, 1e-2, 1e-1])), batch=int(rng.choice([128, 512])))


class Net:
    """The same class is used for separate (one target) and joint (three targets) nets.

    The only difference is `targets`. Loss = mean absolute error on standardised
    targets, averaged over targets, so each target counts equally.
    """

    def __init__(self, cfg, targets, seed):
        self.cfg, self.targets, self.seed = cfg, list(targets), seed

    def _x(self, X):
        gaps = X[self.gap_cols].isna().to_numpy(float)
        Z = ((X.fillna(self.x_med) - self.x_mean) / self.x_std).clip(-8, 8).to_numpy()
        return torch.tensor(np.hstack([Z, gaps]), dtype=torch.float32)

    def fit(self, X, Y, X_stop=None, Y_stop=None, epochs=MAX_EPOCHS):
        torch.manual_seed(self.seed)
        # All scaling numbers come from the rows being fitted, never from later data.
        self.x_med = X.median()
        filled = X.fillna(self.x_med)
        self.x_mean, self.x_std = filled.mean(), filled.std().replace(0, 1)
        self.gap_cols = [c for c in X if X[c].isna().any()]
        Y = Y[self.targets]
        self.y_mean, self.y_std = Y.mean(), Y.std()
        x = self._x(X)
        y = torch.tensor(((Y - self.y_mean) / self.y_std).to_numpy(), dtype=torch.float32)
        known = ~torch.isnan(y)
        y = torch.nan_to_num(y)

        c, size, parts = self.cfg, x.shape[1], []
        for _ in range(c["layers"]):
            parts += [nn.Linear(size, c["width"]), nn.ReLU(), nn.Dropout(c["dropout"])]
            size = c["width"]
        self.net = nn.Sequential(*parts, nn.Linear(size, len(self.targets)))
        opt = torch.optim.AdamW(self.net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])

        self.curve = []  # tuning score after each epoch
        for epoch in range(1, epochs + 1):
            self.net.train()
            for i in torch.randperm(len(x)).split(c["batch"]):
                err = (self.net(x[i]) - y[i]).abs() * known[i]
                loss = (err.sum(0) / known[i].sum(0).clamp(min=1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if X_stop is not None:
                self.curve.append(self.score(X_stop, Y_stop))
                if epoch - 1 - int(np.argmin(self.curve)) >= PATIENCE:
                    break
        return self

    def predict(self, X):
        self.net.eval()
        with torch.no_grad():
            return self.net(self._x(X)).numpy() * self.y_std.to_numpy() + self.y_mean.to_numpy()

    def score(self, X, Y):
        """Mean over targets of MAE / training standard deviation."""
        return float(((Y[self.targets] - self.predict(X)).abs().mean() / self.y_std).mean())


def configs(sampler, n):
    rng = np.random.default_rng(42)
    return [sampler(rng) for _ in range(n)]
