"""Advanced baseline: a recurrent network that outputs the joint table.

A GRU reads the observed track (up to 96 reports: time, position, speed,
course, navigational status); its final state, concatenated with the ship
and trip features (``tabular_features``) and an embedding of the origin,
feeds a head with K x 13 outputs, one softmax over the whole table, trained
by minimising exactly the competition metric. Early stopping and a final
mixing weight with the prior are chosen on 20 % of the training ships.

Runs on the GPU when there is one (the platform has a T4), on CPU
otherwise.
"""

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.baselines import Prior
from benchmark_utils.data import tabular_features
from benchmark_utils.metric import N_BINS, P_MIN, time_bin

MAX_LEN = 64


def _seq(data, km_lat=111.2, km_lon=62.2):
    X, M = data.sequences(
        max_len=MAX_LEN,
        cols=("dt_h", "lat", "lon", "sog", "cog", "heading", "nav"),
    )
    dt, lat, lon, sog, cog = (X[..., i] for i in range(5))
    nav = X[..., 6].astype(np.int64).clip(0, 8)
    c = np.radians(cog)
    F = np.stack(
        [
            dt / 24,
            (lat - 56) * km_lat / 200,
            (lon - 11) * km_lon / 200,
            sog / 15,
            np.cos(c),
            np.sin(c),
            M.astype(np.float32),
        ],
        -1,
    )
    F[~M] = 0
    return F.astype(np.float32), nav * M


class JointGRU:

    def __init__(
        self,
        meta,
        hidden=128,
        epochs=40,
        batch=256,
        lr=2e-3,
        seed=0,
        time_budget_s=900,
    ):
        self.meta, self.classes = meta, meta["classes"]
        self.K = len(self.classes)
        self.hidden, self.epochs, self.batch, self.lr = (
            hidden,
            epochs,
            batch,
            lr,
        )
        self.seed, self.budget = seed, time_budget_s

    def _tab(self, data):
        f = tabular_features(data, self.classes)
        src = f.pop("src_class").to_numpy(np.int64).clip(0, self.K - 1)
        f = f.drop(columns=["nav"]).astype(np.float32)
        return f, src

    def _tensors(self, data, fit_scaler=False):
        import torch

        f, src = self._tab(data)
        if fit_scaler:
            self.mu_, self.sd_ = f.mean(), f.std().replace(0, 1).fillna(1)
            self.cols_ = f.columns
        T = (
            ((f[self.cols_] - self.mu_) / self.sd_)
            .fillna(0)
            .to_numpy(np.float32)
        )
        S, nav = _seq(data)
        return [torch.from_numpy(a) for a in (S, nav, T, src)]

    def _net(self, n_tab):
        import torch
        from torch import nn

        K, H = self.K, self.hidden

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.nav = nn.Embedding(9, 4)
                s.src = nn.Embedding(K, 8)
                s.gru = nn.GRU(7 + 4, H, batch_first=True, num_layers=1)
                s.head = nn.Sequential(
                    nn.Linear(H + n_tab + 8, 256),
                    nn.GELU(),
                    nn.Dropout(0.2),
                    nn.Linear(256, K * N_BINS),
                )

            def forward(s, S, nav, T, src):
                _, h = s.gru(torch.cat([S, s.nav(nav)], -1))
                z = torch.cat([h[-1], T, s.src(src)], -1)
                return s.head(z)  # logits (n, K*B)

        return Net()

    def _logp(self, net, tensors, device):
        import torch

        out = []
        net.eval()
        with torch.no_grad():
            for i in range(0, len(tensors[0]), 2048):
                b = [t[i:i + 2048].to(device) for t in tensors]
                out.append(torch.log_softmax(net(*b), -1).cpu())
        return torch.cat(out).numpy()

    def fit(self, train):
        import time
        import torch

        torch.manual_seed(self.seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        s = train.samples
        self.prior = Prior(self.meta).fit(train)
        tr, va = next(
            GroupShuffleSplit(1, test_size=0.2, random_state=self.seed).split(
                s, groups=s["ship_id"]
            )
        )
        Xtr = self._tensors(train.subset(tr), fit_scaler=True)
        Xva = self._tensors(train.subset(va))
        y = s["y_port"].to_numpy(int) * N_BINS + time_bin(s["y_hours"])
        ytr, yva = torch.from_numpy(y[tr]), y[va]
        net = self._net(Xtr[2].shape[1]).to(device)
        opt = torch.optim.AdamW(
            net.parameters(), lr=self.lr, weight_decay=1e-4
        )
        best, best_state, start, bad = np.inf, None, time.time(), 0
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.epochs):
            net.train()
            perm = torch.randperm(len(ytr), generator=g)
            for i in range(0, len(perm), self.batch):
                j = perm[i:i + self.batch]
                b = [t[j].to(device) for t in Xtr]
                loss = torch.nn.functional.cross_entropy(
                    net(*b), ytr[j].to(device)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            lp = self._logp(net, Xva, device)
            nll = -np.maximum(
                lp[np.arange(len(yva)), yva], np.log(P_MIN)
            ).mean()
            if nll < best - 1e-3:
                best, bad = nll, 0
                best_state = {
                    k: v.detach().clone() for k, v in net.state_dict().items()
                }
            else:
                bad += 1
            if bad >= 5 or time.time() - start > self.budget:
                break
        net.load_state_dict(best_state)
        self.net_, self.device_ = net, device
        P = np.exp(self._logp(net, Xva, device))
        prior = self.prior.P_.ravel()[None]
        self.lam_ = min(
            (0.0, 0.01, 0.03, 0.1, 0.2),
            key=lambda lam: -np.log(
                np.maximum(
                    ((1 - lam) * P + lam * prior)[np.arange(len(yva)), yva],
                    P_MIN,
                )
            ).mean(),
        )
        return self

    def predict(self, data):
        P = np.exp(self._logp(self.net_, self._tensors(data), self.device_))
        P = (1 - self.lam_) * P + self.lam_ * self.prior.P_.ravel()[None]
        return P.reshape(len(data), self.K, N_BINS)


class Solver(CompetSolver):
    name = "GRU-joint"
    requirements = ["pytorch:pytorch"]

    def get_model(self, meta):
        return JointGRU(meta)
