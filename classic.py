"""Lecture pipeline: segmentation + hand-crafted descriptors + classic machine learning.

Pipeline (b) of lecture M7 s.2-3: hand-crafted features -> SVM / Random Forest / ANN / k-NN.
It answers how far the techniques of the course go on the same videos, the same 16 frames and the
same splits given to VideoMAE, and it makes real mistakes that can be explained.

    python classic.py                              # features + model selection + validation
    python classic.py --set segmentation=frame_diff output_dir=runs/<machine>/seg_frame_diff run_tag=

Everything is chosen by group k-fold cross-validation INSIDE train; validation is only used to
report. The test split is never read.
"""
import argparse
import json
import time
from functools import partial

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from vcop.classic.features import FEATURE_SETS, FamilyScaler, clip_features
from vcop.data import SPLITS, check_no_group_leakage, load_clip, load_split
from vcop.device import run_root
from vcop.utils import env_info, load_config, seed_everything, worker_pool


def classifiers(seed):
    """Learning algorithms named in M6 s.42 and M7 s.3-12, with small grids."""
    return {
        "SVM": (SVC(random_state=seed), {"clf__kernel": ["linear", "rbf"], "clf__C": [0.01, 0.1, 1, 10]}),
        "Random Forest": (RandomForestClassifier(500, random_state=seed),
                          {"clf__min_samples_leaf": [1, 3]}),
        "ANN (MLP)": (MLPClassifier((60,), max_iter=400, random_state=seed),  # 60 nodes: M7 s.11
                      {"clf__alpha": [1e-3, 1e-1]}),
        "k-NN": (KNeighborsClassifier(), {"clf__n_neighbors": [1, 5, 9]}),
    }


def _extract(path, cfg):
    return clip_features(load_clip(path, cfg), cfg)


def extract_split(df, cfg):
    """{family: (N, d) array} for all the videos of a split."""
    with worker_pool(cfg) as pool:
        feats = list(pool.map(partial(_extract, cfg=cfg), df.path, chunksize=8))
    return {f: np.stack([x[f] for x in feats]) for f in feats[0]}


def select(feats, families):
    return np.concatenate([feats[f] for f in families], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    out = run_root(cfg) / "classic"  # same machine folder as the VideoMAE runs; computed on CPU
    out.mkdir(parents=True, exist_ok=True)

    splits = {s: load_split(cfg, s) for s in SPLITS}  # test: names only, for the leakage check
    check_no_group_leakage(splits)
    train, val = splits["train"], splits["validation"]

    t0 = time.perf_counter()
    f_train, f_val = extract_split(train, cfg), extract_split(val, cfg)
    feature_time = time.perf_counter() - t0
    print(f"features of {len(train) + len(val)} videos in {feature_time:.0f} s: "
          + ", ".join(f"{k}={v.shape[1]}" for k, v in f_train.items()))

    # Clips of one UCF101 group share actor and scene: a random k-fold would leak them.
    y, y_val = train.label.to_numpy(), val.label.to_numpy()
    groups = (train.cls + "_" + train.group.astype(str)).to_numpy()
    n_groups = train.groupby("cls").group.nunique().min()
    cv = StratifiedGroupKFold(min(cfg["cv_folds"], n_groups), shuffle=True, random_state=cfg["seed"])

    models = classifiers(cfg["seed"])
    experiments = [(fs, "SVM") for fs in FEATURE_SETS] + [("all", c) for c in models if c != "SVM"]
    rows, best = [], None
    for feature_set, clf_name in experiments:
        families = FEATURE_SETS[feature_set]
        clf, grid = models[clf_name]
        pipe = Pipeline([("scale", FamilyScaler([f_train[f].shape[1] for f in families])), ("clf", clf)])
        t0 = time.perf_counter()
        search = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=cfg["num_workers"] or 1)
        search.fit(select(f_train, families), y, groups=groups)
        fit_time = time.perf_counter() - t0
        pred = search.predict(select(f_val, families))
        i = search.best_index_
        rows.append({"features": feature_set, "classifier": clf_name,
                     "params": {k[5:]: v for k, v in search.best_params_.items()},
                     "cv_acc": float(search.cv_results_["mean_test_score"][i]),
                     "cv_std": float(search.cv_results_["std_test_score"][i]),
                     "train_acc": accuracy_score(y, search.predict(select(f_train, families))),
                     "val_acc": accuracy_score(y_val, pred),
                     "val_macro_f1": f1_score(y_val, pred, average="macro"),
                     "fit_time_s": round(fit_time, 1)})
        r = rows[-1]
        print(f"{feature_set:<11} {clf_name:<14} cv {r['cv_acc']:.3f} +- {r['cv_std']:.3f} | "
              f"val {r['val_acc']:.3f} | {r['params']}")
        if best is None or r["cv_acc"] > best[0]["cv_acc"]:  # chosen by CV on train, not by val
            best = (r, search.best_estimator_, pred)

    chosen, model, pred = best
    labels, classes = list(range(len(cfg["classes"]))), cfg["classes"]
    val[["path", "cls"]].assign(pred=[classes[i] for i in pred]).to_csv(
        out / "val_predictions.csv", index=False)
    joblib.dump({"model": model, "families": FEATURE_SETS[chosen["features"]], "cfg": cfg},
                out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps({
        "config": cfg, "env": env_info("cpu"), "feature_dims": {k: v.shape[1] for k, v in f_train.items()},
        "feature_time_s": round(feature_time, 1),
        "feature_ms_per_video": round(1000 * feature_time / (len(train) + len(val)), 1),
        "experiments": rows, "selected": chosen,
        "val": {"acc": chosen["val_acc"], "macro_f1": chosen["val_macro_f1"],
                "report": classification_report(y_val, pred, labels=labels, target_names=classes,
                                                output_dict=True, zero_division=0),
                "confusion_matrix": confusion_matrix(y_val, pred, labels=labels).tolist()},
    }, indent=2))
    print(f"selected by CV: {chosen['features']} + {chosen['classifier']} -> "
          f"val acc {chosen['val_acc']:.4f}, macro-F1 {chosen['val_macro_f1']:.4f} | {out}")


if __name__ == "__main__":
    main()
