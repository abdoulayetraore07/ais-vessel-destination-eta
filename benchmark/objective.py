"""Objective: what a submission is evaluated on, and how.

Task (Sea-Lane): for a commercial ship caught at sea, give 25 scenarios of
where it will be 1, 2, 4, 8, 16 and 24 hours later (``(n, 25, 6, 2)``, km).
Score: the energy score of the scenarios against the observed positions,
each horizon scaled by the error of a "the ship stays still" forecast
(``benchmark_utils/metric.py``), lower is better. Optional second task: the
joint table of next stop x time to arrival (``predict_proba``, v3), scored
by its negative log-likelihood (``nll_*``).

Repetitions 0..N_FOLDS-1 cross-validate the solver on the training data by
forward chaining (``benchmark_utils/cv.py``: validate on a later block of
days, train on what had arrived 3 days before, one sample per ship, 10 %
of the ships never in training, like the test). The CV scores weigh each
validation trip by its duration, since the test snapshots meet a trip in
proportion to its duration. Repetition N_FOLDS trains on the whole
training set: its predictions on both test sets are the ones the scoring
program scores.

Every run reports the public scores: the score, the energy score in km,
short (1-4 h) and long (8-24 h) horizons, each horizon in km, the
variogram score (do the scenarios move like ships between horizons?), the
coverage of the central 80 % region (0.8 when calibrated), and the score
on ships seen in training (A) and new ships (B).
"""

import numpy as np
from benchopt import BaseObjective
from sklearn.model_selection import GroupKFold

from benchmark_utils.baselines import crew_class
from benchmark_utils.cv import ForwardChain
from benchmark_utils.metric import (NAME, check_paths, check_proba,
                                    port_scores, track_scores)

N_FOLDS = 3


class Objective(BaseObjective):

    name = "port-oracle-sea-lane"
    url = "https://github.com/x-datascience-datacamp/template_codabench"

    requirements = ["scikit-learn", "pyarrow"]

    min_benchopt_version = "1.10.0"

    # Each solver trains once per fold (no convergence curve).
    sampling_strategy = "run_once"

    def set_data(self, train, public, private, meta):
        self.train, self.public, self.private = train, public, private
        self.meta = meta
        self.n_classes = len(meta["classes"])
        if "cv_day" in train.samples:  # forward chaining, test-shaped
            self.cv = ForwardChain(n_splits=N_FOLDS)
            self.cv_metadata = {}
        else:
            self.cv = GroupKFold(n_splits=N_FOLDS, shuffle=True,
                                 random_state=self.get_seed())
            self.cv_metadata = {
                "groups": train.samples["ship_id"].to_numpy()}
        seen = set(train.samples["ship_id"])
        self.public_seen = public.samples["ship_id"].isin(seen).to_numpy()
        self.y_pub = public.samples
        if "crew_dest" in public.samples:
            self.y_pub = public.samples.assign(crew_class=crew_class(
                train.samples, public.samples, self.n_classes))

    def split(self, cv_fold, samples):
        tr, va = cv_fold
        return self.train.subset(tr), self.train.subset(va)

    def get_objective(self):
        # Repetitions 0..N_FOLDS-1: one CV fold each. Repetition N_FOLDS (the
        # phase config runs N_FOLDS + 1): the whole training set, whose
        # model alone predicts the test sets for the scoring program.
        if self.get_current("repetition") >= N_FOLDS:
            self.val = None
            return dict(train=self.train, meta=self.meta)
        train, self.val = self.get_split(self.train.samples)
        return dict(train=train, meta=self.meta)

    def _paths(self, model, data):
        return check_paths(model.predict(data.drop_targets()), len(data))

    def _proba(self, model, data):
        if not hasattr(model, "predict_proba"):
            return None
        P = model.predict_proba(data.drop_targets())
        return check_proba(P, len(data), self.n_classes)

    def evaluate_result(self, model):
        y_pub = self.y_pub
        X_pub = self._paths(model, self.public)
        res = {"full_fit": float(self.val is None),
               **track_scores(y_pub, X_pub, "public")}
        P_pub = self._proba(model, self.public)
        if P_pub is not None:
            res.update(port_scores(y_pub, P_pub, "public"))
        if self.val is not None:
            y_val = self.val.samples
            w_val = (y_val["elapsed_h"] + y_val["y_hours"]).to_numpy()
            res.update(track_scores(y_val, self._paths(model, self.val),
                                    "cv", w_val))
            P_val = self._proba(model, self.val)
            if P_val is not None:
                res.update(port_scores(y_val, P_val, "cv", w_val))
        for region, m in (("A", self.public_seen), ("B", ~self.public_seen)):
            if m.any():
                res[f"{NAME}_public_{region}"] = track_scores(
                    y_pub[m].reset_index(drop=True), X_pub[m], "x"
                )[f"{NAME}_x"]
        # The scoring program scores the test-set predictions of the
        # whole-training-set model (or, without it, the fold average).
        res["public_pred"] = X_pub.astype(np.float32)
        res["private_pred"] = self._paths(
            model, self.private).astype(np.float32)
        if P_pub is not None:
            res["public_proba"] = P_pub.astype(np.float32)
            res["private_proba"] = self._proba(
                model, self.private).astype(np.float32)
        return res

    def get_one_result(self):
        # "The ship stays still", to validate the metric in benchopt test.
        from benchmark_utils.tracks import last_state, repeat_paths

        class Static:
            def predict(self, data):
                X0, _, _ = last_state(data)
                return repeat_paths(X0[:, None, :].repeat(6, axis=1))
        return dict(model=Static())
