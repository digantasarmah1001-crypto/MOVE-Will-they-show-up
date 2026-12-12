from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from thesis.data.datasets import hotel_data, noshow_data
from thesis.data.features import split
from thesis.eval.metrics import bootstrap_diff, evaluate
from thesis.models.move import fit_prior

root = Path(__file__).resolve().parent.parent
GRID = [dict(learning_rate=lr, num_leaves=nl, min_child_samples=mc)
        for lr in [0.02, 0.05, 0.1] for nl in [15, 31, 63] for mc in [20, 100]]


def tune(X, y, fit, val):
    # pick settings and number of trees on the last training weeks, never on the test weeks
    trials = []
    for g in GRID:
        m = LGBMClassifier(n_estimators=3000, verbose=-1, random_state=0, **g)
        m.fit(X.loc[fit], y[fit], eval_X=X.loc[val], eval_y=y[val], callbacks=[early_stopping(100, verbose=False)])
        trials.append((m.best_score_["valid_0"]["binary_logloss"], m.best_iteration_, g))
    loss, trees, best = min(trials, key=lambda t: t[0])
    return {"n_estimators": trees, "verbose": -1, "random_state": 0, **best}, loss


rows, tuning = [], []
for name, d, split_date, val_date in [("noshow", noshow_data(), "2016-05-25", "2016-05-18"),
                                      ("hotel", hotel_data(), "2016-12-31", "2016-10-31")]:
    X, y, shows, visits = d["X"], d["y"], d["shows"], d["visits"]
    tr, te = (part.index for part in split(d["df"], d["date"], split_date))
    fit, val = (part.index for part in split(d["df"].loc[tr], d["date"], val_date))
    lgbm, val_loss = tune(X, y, fit, val)
    tuning.append({"dataset": name, "val_log_loss": val_loss, **lgbm})
    # isotonic step learned on the validation weeks from a model that never saw them
    early = LGBMClassifier(**lgbm).fit(X.loc[fit], y[fit])
    iso = IsotonicRegression(out_of_bounds="clip").fit(early.predict_proba(X.loc[val])[:, 1], y[val])
    a, b = fit_prior(shows[tr].values, visits[tr].values, y[tr].values)
    dummies = pd.get_dummies(X, drop_first=True, dtype=float)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(dummies.loc[tr], y[tr])
    preds = {"base rate": np.full(len(te), y[tr].mean()),
             "MOVE C": ((shows[te] + 2) / (visits[te] + 3)).values,
             "tuned MOVE C": ((shows[te] + a) / (visits[te] + a + b)).values,
             "logistic regression": lr.predict_proba(dummies.loc[te])[:, 1],
             "LightGBM": LGBMClassifier(**lgbm).fit(X.loc[tr], y[tr]).predict_proba(X.loc[te])[:, 1],
             "LightGBM + isotonic": iso.predict(early.predict_proba(X.loc[te])[:, 1])}
    pd.DataFrame(preds, index=te).to_parquet(root / f"data/processed/preds_{name}.parquet")
    for model, p in preds.items():
        diff = [np.nan] * 3 if model == "MOVE C" else bootstrap_diff(y[te].values, p, preds["MOVE C"], d["people"][te].values)
        rows.append({"dataset": name, "model": model, "stratum": "all", "n": len(te), **evaluate(y[te], p),
                     "vs_MOVE": diff[0], "ci_low": diff[1], "ci_high": diff[2]})
        for s in d["strata"].cat.categories:
            m = (d["strata"][te] == s).values
            rows.append({"dataset": name, "model": model, "stratum": s, "n": m.sum(), **evaluate(y[te][m], p[m])})
out = pd.DataFrame(rows)
out.to_csv(root / "results/tables/baselines.csv", index=False)
pd.DataFrame(tuning).to_csv(root / "results/tables/lightgbm_tuning.csv", index=False)
print(out[out.stratum == "all"].drop(columns="stratum").round(3).to_string(index=False))
