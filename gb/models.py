"""The models. All of them see exactly the same inputs."""
import lightgbm as lgb
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)  # run.py trains several models side by side instead
MAX_EPOCHS, PATIENCE = 60, 8


def naive(X, target, days):
    return X[f"x_{target}_lag{days}d"].to_numpy()


# ---------- LightGBM: one model per target ----------
def sample_lgbm(rng):
    return dict(num_leaves=int(rng.choice([15, 31, 63, 127])), learning_rate=float(rng.choice([0.02, 0.05, 0.1])),
                min_child_samples=int(rng.choice([20, 50, 100, 200])), colsample_bytree=float(rng.choice([0.5, 0.7, 1.0])),
                subsample=float(rng.choice([0.6, 0.8, 1.0])), reg_lambda=float(rng.choice([0, 1, 10])))


def fit_lgbm(cfg, X, y, X_stop=None, y_stop=None, rounds=2000, seed=0):
    ok = y.notna()
    m = lgb.LGBMRegressor(objective="l1", n_estimators=rounds, subsample_freq=1, random_state=seed,
                          n_jobs=1, verbose=-1, **cfg)
    if X_stop is None:
        return m.fit(X[ok], y[ok])
    ok2 = y_stop.notna()
    return m.fit(X[ok], y[ok], eval_set=[(X_stop[ok2], y_stop[ok2])], eval_metric="l1",
                 callbacks=[lgb.early_stopping(50, verbose=False)])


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

        self.best_score, self.best_epoch, best_state = np.inf, epochs, None
        for epoch in range(1, epochs + 1):
            self.net.train()
            for i in torch.randperm(len(x)).split(c["batch"]):
                err = (self.net(x[i]) - y[i]).abs() * known[i]
                loss = (err.sum(0) / known[i].sum(0).clamp(min=1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if X_stop is not None:
                score = self.score(X_stop, Y_stop)
                if score < self.best_score:
                    self.best_score, self.best_epoch = score, epoch
                    best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                elif epoch - self.best_epoch >= PATIENCE:
                    break
        if best_state:
            self.net.load_state_dict(best_state)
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
