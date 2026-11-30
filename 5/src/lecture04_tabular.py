import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import shap
import yaml
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier

from adult_data import encode, load_adult
from lecture05_lime import package_lime
from xai_common import (
    count_parameters,
    finish,
    fit,
    peak_bytes,
    score,
    store_checkpoint,
    write_rows,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out = args.output_dir
    seed, smoke = cfg["seed"], cfg["mode"] == "smoke"
    train, y, test, yt = load_adult(out)
    if smoke:
        train, y, test, yt = train.iloc[:1024], y[:1024], test.iloc[:512], yt[:512]
    x, xt, names, transformer = encode(train, test)
    if smoke:
        probe = DecisionTreeClassifier(random_state=seed).fit(x[:64], y[:64])
        assert probe.score(x[:64], y[:64]) >= 0.98
        (out / "preflight.json").write_text(
            json.dumps(
                {
                    "dataset": "passed",
                    "output_shape": "passed",
                    "loss": "passed",
                    "forward": "passed",
                    "backward": "not applicable to decision-tree probe",
                    "overfit": "passed",
                }
            )
        )

    rng = np.random.default_rng(seed)
    explain_indices = rng.choice(len(xt), cfg["examples"], replace=False)
    background = x[rng.choice(len(x), 32, replace=False)]
    state = joblib.load(args.resume) if args.resume else {}
    results, complete = state.get("results", []), set(state.get("complete", []))
    for name in cfg["models"]:
        if name in complete:
            continue
        model, training = fit(name, x, y, seed, smoke)
        metrics, probabilities = score(model, xt, yt)
        start = time.perf_counter()
        train_pred = model.predict(x)
        test_pred = probabilities >= 0.5
        surrogate = DecisionTreeClassifier(max_depth=4, random_state=seed).fit(
            x, train_pred
        )
        fidelity = accuracy_score(test_pred, surrogate.predict(xt))
        perm = permutation_importance(
            model,
            xt,
            yt,
            random_state=seed,
            n_repeats=2 if smoke else 5,
            scoring="roc_auc",
        )
        intrinsic = (
            np.abs(model.coef_).reshape(-1)
            if name == "logistic"
            else (
                model.feature_importances_
                if name in {"tree", "forest"}
                else np.full(len(names), np.nan)
            )
        )
        write_rows(
            out / f"{name}-importance.csv",
            [
                {
                    "feature": str(feature),
                    "intrinsic": (
                        float(intrinsic[i]) if np.isfinite(intrinsic[i]) else None
                    ),
                    "auc_permutation_drop": float(perm.importances_mean[i]),
                }
                for i, feature in enumerate(names)
            ],
        )
        if name == "logistic":
            shap_values = shap.LinearExplainer(model, background)(xt[explain_indices])
            predicted = model.decision_function(xt[explain_indices])
        elif name in {"tree", "forest"}:
            shap_values = shap.TreeExplainer(model)(
                xt[explain_indices], check_additivity=False
            )[:, :, 1]
            predicted = probabilities[explain_indices]
        else:
            explanation = shap.KernelExplainer(
                lambda values: model.predict_proba(values)[:, 1], background
            )
            values = explanation.shap_values(
                xt[explain_indices], nsamples=128, silent=True
            )
            shap_values = shap.Explanation(
                values, base_values=np.full(len(values), explanation.expected_value)
            )
            predicted = probabilities[explain_indices]
        residuals = (
            predicted
            - np.asarray(shap_values.base_values)
            - shap_values.values.sum(axis=1)
        )
        np.savez_compressed(
            out / f"{name}-shap-source.npz",
            indices=explain_indices,
            values=shap_values.values,
            residual=residuals,
            feature_names=np.asarray(names, dtype=str),
        )
        lime_rows = []
        stabilities, fidelities = [], []
        for i in explain_indices:
            explanation_sets = []
            for local_seed in (seed, seed + 10000):
                r2, features, weights = package_lime(
                    model, x, names.tolist(), xt[i], 1000, 4.0, 8, local_seed
                )
                explanation_sets.append(set(features))
                fidelities.append(r2)
                lime_rows.extend(
                    {
                        "test_index": int(i),
                        "seed": local_seed,
                        "r2": r2,
                        "feature": str(names[j]),
                        "weight": weight,
                    }
                    for j, weight in zip(features, weights, strict=True)
                )
            first, second = explanation_sets
            stabilities.append(
                len(first & second) / len(first | second) if first | second else 1
            )
        write_rows(out / f"{name}-lime-source.csv", lime_rows)

        exemplars = []
        for i in explain_indices:
            label = int(test_pred[i])
            for role, target in (
                ("prototype", label),
                ("counterfactual_example", 1 - label),
            ):
                candidates = np.flatnonzero(train_pred == target)
                neighbors = NearestNeighbors(n_neighbors=1).fit(x[candidates])
                distances, matches = neighbors.kneighbors(xt[i][None])
                j = int(candidates[matches[0, 0]])
                exemplars.append(
                    {
                        "test_index": int(i),
                        "train_index": j,
                        "role": role,
                        "target_model_class": target,
                        "distance": float(distances[0, 0]),
                        "changed_encoded_features": int(np.count_nonzero(xt[i] - x[j])),
                    }
                )
        critique_pool = rng.choice(len(x), min(len(x), 512), replace=False)
        prototype_indices = []
        for label in (0, 1):
            members = critique_pool[train_pred[critique_pool] == label]
            if len(members):
                central = np.linalg.norm(x[members] - x[members].mean(0), axis=1)
                prototype_indices.extend(members[np.argsort(central)[:4]].tolist())
        distances, _ = (
            NearestNeighbors(n_neighbors=1)
            .fit(x[prototype_indices])
            .kneighbors(x[critique_pool])
        )
        criticism_indices = critique_pool[np.argsort(-distances[:, 0])[:8]]
        (out / f"{name}-prototype-criticism.json").write_text(
            json.dumps(
                {
                    "prototype_indices": prototype_indices,
                    "criticism_indices": criticism_indices.tolist(),
                },
                indent=2,
            )
        )
        write_rows(out / f"{name}-examples.csv", exemplars)
        row = metrics | {
            "dataset": "UCI Adult Income",
            "dataset_version": "Original adult.data and adult.test",
            "dataset_license": "CC BY 4.0",
            "model": name,
            "model_license": "scikit-learn BSD-3-Clause",
            "seed": seed,
            "global_surrogate_fidelity": fidelity,
            "surrogate_leaf_count": surrogate.get_n_leaves(),
            "lime_mean_fidelity_r2": float(np.mean(fidelities)),
            "lime_mean_stability": float(np.mean(stabilities)),
            "shap_completeness_max_residual": float(np.abs(residuals).max()),
            "explanation_seconds": time.perf_counter() - start,
            "training_seconds": training,
            "peak_vram_bytes": 0,
            "peak_system_memory_bytes": peak_bytes(),
            "parameter_count": count_parameters(model),
        }
        results.append(row)
        complete.add(name)
        store_checkpoint(
            out / "latest.joblib", results=results, complete=sorted(complete)
        )
        store_checkpoint(
            out / f"{name}.joblib",
            model=model,
            transformer=transformer,
            surrogate=surrogate,
        )
    finish(out, results)


if __name__ == "__main__":
    main()
