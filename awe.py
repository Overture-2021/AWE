import numpy as np
import torch
from torch import nn


class Probe:
    """Correctness probe q_hat: five bootstrap MLP heads on standardized features.

    X is an array with one feature vector per answer (hidden states of the frozen policy,
    mean-pooled over the answer tokens) and y the array of answer-key labels.
    Probe(X, y) trains; probe(X) scores.
    """

    def __init__(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = (X - self.mu) / self.sd
        self.heads = []
        for seed in (1, 18, 35, 52, 69):
            g = torch.Generator().manual_seed(seed)
            torch.manual_seed(seed)
            i = torch.randint(0, len(X), (len(X),), generator=g).numpy()
            Xb = torch.tensor(X[i], dtype=torch.float32)
            yb = torch.tensor(y[i], dtype=torch.float32)
            pos = float(yb.mean())
            head = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(128, 1))
            opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
            loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
            for epoch in range(60):
                perm = torch.randperm(len(Xb), generator=g.manual_seed(seed * 1000 + epoch))
                for j in perm.split(512):
                    opt.zero_grad()
                    loss(head(Xb[j]).squeeze(-1), yb[j]).backward()
                    opt.step()
            self.heads.append(head.eval())

    @torch.no_grad()
    def __call__(self, X):
        X = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        return np.mean([torch.sigmoid(h(X).squeeze(-1)).numpy() for h in self.heads], axis=0)


def awe(v, q_hat):
    """Accept-weighted error of one rollout batch: the mean of v * (1 - q_hat)."""
    return np.mean(v * (1 - q_hat))


def _smooth(x):
    return np.array([np.mean(x[max(0, t - 4):t + 1]) for t in range(len(x))])


def alarm(run, reference):
    """First step at which a run's per-step AWE series raises the alarm, or None.

    Both series are averaged over the current and four preceding steps. The alarm is raised
    at the third consecutive step above the 95th percentile of the in-distribution reference
    series. The paper also standardizes both series by the reference's mean and standard
    deviation; that changes no comparison, so it is left out.
    """
    theta = np.quantile(_smooth(reference), 0.95)
    streak = 0
    for t, a in enumerate(_smooth(run)):
        streak = streak + 1 if a > theta else 0
        if streak == 3:
            return t
