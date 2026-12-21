"""Objective: what a submission is evaluated on, and how.

Task: for a commercial ship caught in the middle of a trip, predict jointly
**where** it will stop next (one of K ports or exits of the covered area) and
**when** (13 bins of remaining hours). Score: the mean negative
log-likelihood of the observed (destination, time bin) pair
(``benchmark_utils/metric.py``), lower is better.

The objective cross-validates the solver on the training data, one fold per
repetition (run with ``n_repetitions`` equal to ``N_FOLDS``). Folds are
grouped by ship, so a fold model is always scored on ships it never saw:
``nll_cv`` estimates the hardest case, the "new ship" region of the test
set. Train trips are cut uniformly over the trip, while the test sets are
calendar snapshots, which meet a trip in proportion to its duration: the
CV scores weigh each validation trip by its duration to match. The fold
model is then scored on the public test set (labels shipped,
``nll_public``), and its predictions on the private test set are returned
for the scoring program (``private_pred``).

Every split also reports the "where" and "when" parts of the score
(``where_*`` + ``when_*`` = ``nll_*``) and the top-1 destination accuracy,
and the public set is broken down into ships seen in training (region A)
and new ships (region B), and the public set reports ``brier_crew``: how
well the model knows when the crew's typed destination is wrong.
"""

import numpy as np
from benchopt import BaseObjective
from sklearn.model_selection import GroupKFold

from benchmark_utils.baselines import crew_class
from benchmark_utils.metric import NAME, all_scores, check_proba

N_FOLDS = 3


class Objective(BaseObjective):

    name = "ais-vessel-destination-eta"
    url = "https://github.com/x-datascience-datacamp/template_codabench"

    requirements = ["scikit-learn", "pyarrow"]

    min_benchopt_version = "1.10.0"

    # Each solver trains once per fold (no convergence curve).
    sampling_strategy = "run_once"

    def set_data(self, train, public, private, meta):
        self.train, self.public, self.private = train, public, private
        self.meta = meta
        self.n_classes = len(meta["classes"])
        self.cv = GroupKFold(n_splits=N_FOLDS, shuffle=True,
                             random_state=self.get_seed())
        self.cv_metadata = {"groups": train.samples["ship_id"].to_numpy()}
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
        # The fold follows the repetition index.
        train, self.val = self.get_split(self.train.samples)
        return dict(train=train, meta=self.meta)

    def _predict(self, model, data):
        P = model.predict(data.drop_targets())
        return check_proba(P, len(data), self.n_classes)

    def evaluate_result(self, model):
        y_val = self.val.samples
        y_pub = self.y_pub
        P_pub = self._predict(model, self.public)
        w_val = (y_val["elapsed_h"] + y_val["y_hours"]).to_numpy()
        res = {
            **all_scores(y_val, self._predict(model, self.val), "cv", w_val),
            **all_scores(y_pub, P_pub, "public"),
        }
        for region, m in (("A", self.public_seen), ("B", ~self.public_seen)):
            if m.any():
                res[f"{NAME}_public_{region}"] = all_scores(
                    y_pub[m], P_pub[m], "x")[f"{NAME}_x"]
        # Scored by the scoring program against the hidden labels.
        res["private_pred"] = self._predict(
            model, self.private).astype(np.float32)
        return res

    def get_one_result(self):
        # The training prior, to validate the metric in ``benchopt test``.
        from benchmark_utils.baselines import Prior
        return dict(model=Prior(self.meta).fit(self.train))
