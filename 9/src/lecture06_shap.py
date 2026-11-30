import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import shap
import yaml
from sklearn.datasets import load_breast_cancer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
from matplotlib import pyplot as plt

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


def explain(name, model, background, samples, seed, budget):
    np.random.seed(seed)
    if name == "logistic":
        explanation = shap.LinearExplainer(model, background)(samples)
        prediction = model.decision_function(samples)
    elif name in {"forest", "tree", "boosting"}:
        explanation = shap.TreeExplainer(model)(samples, check_additivity=False)
        prediction = (
            model.decision_function(samples)
            if name == "boosting"
            else model.predict_proba(samples)[:, 1]
        )
    else:
        positive = lambda matrix: model.predict_proba(matrix)[:, 1]
        explainer = shap.KernelExplainer(positive, background)
        values = explainer.shap_values(
            samples, nsamples=budget, l1_reg="num_features(10)", silent=True
        )
        explanation = shap.Explanation(
            values=values,
            data=samples,
            base_values=np.full(len(samples), float(explainer.expected_value)),
        )
        prediction = positive(samples)
    values = np.asarray(explanation.values)
    base = np.asarray(explanation.base_values)
    if values.ndim == 3:
        values, base = values[:, :, 1], base[:, 1]
    base = np.broadcast_to(base, (len(samples),))
    assert (
        values.shape == samples.shape
        and np.isfinite(values).all()
        and np.isfinite(base).all()
    )
    residual = prediction - (base + values.sum(axis=1))
    return values, base, prediction, residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out = args.output_dir
    seed = cfg["seed"]
    smoke = cfg["mode"] == "smoke"
    group_frames = None
    if cfg["dataset"] == "adult":
        train, y, test, yt = load_adult(out)
        if smoke:
            train, y, test, yt = (
                train.iloc[:1024],
                y[:1024],
                test.iloc[:1024],
                yt[:1024],
            )
        x, xt, names, _ = encode(train, test)
        group_frames = test[["sex", "race"]]
        dataset, version = "UCI Adult Income", "Original adult.data and adult.test"
    else:
        data = load_breast_cancer()
        assert data.data.shape == (569, 30)
        x, xt, y, yt = train_test_split(
            data.data,
            1 - data.target,
            test_size=0.25,
            random_state=seed,
            stratify=data.target,
        )
        scaler = StandardScaler().fit(x)
        x, xt = scaler.transform(x), scaler.transform(xt)
        names = data.feature_names
        dataset, version = (
            "Breast Cancer Wisconsin Diagnostic",
            "UCI WDBC 569 records via scikit-learn",
        )
    background_rng = np.random.default_rng(seed)
    background_indices = background_rng.choice(
        len(x), size=12 if smoke else 24, replace=False
    )
    background = x[background_indices]
    state = joblib.load(args.resume) if args.resume else {}
    records = state.get("records", [])
    completed = set(state.get("completed", []))
    (out / "background-indices.json").write_text(
        json.dumps(background_indices.tolist())
    )
    for model_offset, name in enumerate(cfg["models"]):
        rng = np.random.default_rng(seed + model_offset + 1)
        if name in completed:
            continue
        model, seconds = fit(name, x, y, seed, smoke)
        metrics, probabilities = score(model, xt, yt)
        correct = (probabilities >= 0.5) == yt
        order = rng.permutation(len(xt))
        observed = order[: cfg["examples"]].copy()
        for slot, group in ((0, correct), (1, ~correct)):
            eligible = np.flatnonzero(group)
            if len(eligible) and not group[observed].any():
                observed[slot] = eligible[0]
        begin = time.perf_counter()
        values, base, prediction, residual = explain(
            name, model, background, xt[observed], seed, cfg["nsamples"]
        )
        shap_seconds = time.perf_counter() - begin
        residual_max = np.max(np.abs(residual))
        assert residual_max < 1e-3, f"SHAP local accuracy failed: {residual_max}"
        deep_seconds, deep_residual = None, None
        if name == "mlp":
            import torch
            from torch import nn

            layers = []
            for i, (weights, bias) in enumerate(
                zip(model.coefs_, model.intercepts_, strict=True)
            ):
                layer = nn.Linear(
                    weights.shape[0], weights.shape[1], dtype=torch.float64
                )
                with torch.no_grad():
                    layer.weight.copy_(torch.as_tensor(weights.T))
                    layer.bias.copy_(torch.as_tensor(bias))
                layers.append(layer)
                layers.append(nn.ReLU() if i + 1 < len(model.coefs_) else nn.Sigmoid())
            exported = nn.Sequential(*layers).eval()
            sample_tensor = torch.as_tensor(xt[observed], dtype=torch.float64)
            with torch.no_grad():
                deep_prediction = exported(sample_tensor).flatten().numpy()
            np.testing.assert_allclose(
                deep_prediction, prediction, rtol=5e-5, atol=1e-6
            )
            start = time.perf_counter()
            deep = shap.DeepExplainer(
                exported, torch.as_tensor(background, dtype=torch.float64)
            )
            deep_values = np.asarray(deep.shap_values(sample_tensor)).reshape(
                sample_tensor.shape
            )
            deep_seconds = time.perf_counter() - start
            deep_base = float(np.asarray(deep.expected_value).item())
            deep_error = deep_prediction - deep_base - deep_values.sum(axis=1)
            deep_residual = float(np.abs(deep_error).max())
            assert np.isfinite(deep_values).all() and deep_residual < 1e-3
        folder = out / name
        folder.mkdir(exist_ok=True)
        np.savez_compressed(
            folder / "plot-source.npz",
            values=values,
            base=base,
            prediction=prediction,
            residual=residual,
            index=observed,
            features=xt[observed],
            names=np.asarray(names, dtype=str),
            truth=yt[observed],
            correct=correct[observed],
        )
        write_rows(
            folder / "heldout-predictions.csv",
            [
                {
                    "test_index": i,
                    "target": int(label),
                    "p_positive": float(probability),
                }
                for i, (label, probability) in enumerate(
                    zip(yt, probabilities, strict=True)
                )
            ],
        )
        if name == "mlp":
            np.savez_compressed(
                folder / "deep-explanation-source.npz",
                test_indices=observed,
                values=deep_values,
                base=deep_base,
                residual=deep_error,
            )
        importance = np.abs(values).mean(axis=0)

        selection = rng.choice(len(x), size=min(cfg["examples"], len(x)), replace=False)
        training_values, *_ = explain(
            name, model, background, x[selection], seed, cfg["nsamples"]
        )
        ranking = np.abs(training_values).mean(axis=0)
        np.savez_compressed(
            folder / "feature-selection-source.npz",
            train_indices=selection,
            shap_values=training_values,
            mean_abs_shap=ranking,
        )
        keep = np.argsort(-ranking, kind="stable")[: max(1, len(names) * 3 // 4)]
        reduced, refit_time = fit(name, x[:, keep], y, seed, smoke)
        reduced_metrics, _ = score(reduced, xt[:, keep], yt)
        permutation = permutation_importance(
            model,
            xt,
            yt,
            n_repeats=2 if smoke else 5,
            random_state=seed,
            scoring="roc_auc",
            n_jobs=1,
        )
        lime_ranking = np.zeros(len(names))
        for index in observed[: min(8, len(observed))]:
            _, selected, weights = package_lime(
                model, x, names.tolist(), xt[index], 500, 4.0, 8, seed
            )
            for feature, weight in zip(selected, weights, strict=True):
                lime_ranking[feature] += abs(weight)
        lime_ranking /= min(8, len(observed))
        write_rows(
            folder / "importance-comparison.csv",
            [
                {
                    "feature": str(feature),
                    "mean_abs_shap": float(importance[i]),
                    "permutation_auc_drop": float(permutation.importances_mean[i]),
                    "mean_abs_lime": float(lime_ranking[i]),
                    "kept_after_ablation": i in keep,
                }
                for i, feature in enumerate(names)
            ],
        )
        if group_frames is not None:
            group_rows = []
            for trait in group_frames:
                for category in group_frames[trait].dropna().unique().tolist():
                    mask = group_frames[trait].eq(category).to_numpy()
                    pos = (yt == 1) & mask
                    neg = (yt == 0) & mask
                    label = probabilities >= 0.5
                    group_rows.append(
                        {
                            "trait": trait,
                            "group": str(category),
                            "count": int(mask.sum()),
                            "accuracy": float((label[mask] == yt[mask]).mean()),
                            "positive_rate": float(label[mask].mean()),
                            "tpr": float(label[pos].mean()) if pos.any() else None,
                            "fpr": float(label[neg].mean()) if neg.any() else None,
                        }
                    )
            write_rows(folder / "groups.csv", group_rows)
        exp = shap.Explanation(
            values=values,
            base_values=base,
            data=xt[observed],
            feature_names=names.tolist(),
        )
        shap.plots.beeswarm(exp, max_display=12, show=False)
        plt.savefig(folder / "beeswarm.png", bbox_inches="tight", dpi=150)
        plt.close()
        shap.plots.waterfall(exp[0], max_display=12, show=False)
        plt.savefig(folder / "waterfall.png", bbox_inches="tight", dpi=150)
        plt.close()
        top = importance.argmax()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(xt[observed, top], values[:, top])
        ax.set(xlabel=str(names[top]), ylabel="SHAP value")
        fig.savefig(folder / "dependence.png", bbox_inches="tight", dpi=150)
        plt.close(fig)
        shap.force_plot(
            float(base[0]),
            values[0],
            xt[observed][0],
            feature_names=names.tolist(),
            matplotlib=True,
            show=False,
            figsize=(14, 3),
        )
        plt.savefig(folder / "force.png", bbox_inches="tight", dpi=150)
        plt.close()
        shap.decision_plot(
            float(base.mean()),
            values[:8],
            xt[observed][:8],
            feature_names=names.tolist(),
            show=False,
        )
        plt.savefig(folder / "decision.png", bbox_inches="tight", dpi=150)
        plt.close()
        rankings = [
            set(np.argsort(-v, kind="stable")[:10])
            for v in (importance, permutation.importances_mean, lime_ranking)
        ]
        overlaps = [len(a & b) / len(a | b) for a, b in combinations(rankings, 2)]
        record = metrics | {
            "model": name,
            "dataset": dataset,
            "dataset_version": version,
            "dataset_license": "CC BY 4.0",
            "model_license": "scikit-learn BSD-3-Clause",
            "seed": seed,
            "explainer": {
                "logistic": "LinearExplainer",
                "boosting": "TreeExplainer",
                "forest": "TreeExplainer",
                "mlp": "KernelExplainer",
            }[name],
            "shap_seconds": shap_seconds,
            "max_local_accuracy_error": float(residual_max),
            "deep_explainer_seconds": deep_seconds,
            "deep_explainer_max_residual": deep_residual,
            "ablation_accuracy": reduced_metrics["accuracy"],
            "accuracy_change": reduced_metrics["accuracy"] - metrics["accuracy"],
            "shap_vs_permutation_top10_jaccard": overlaps[0],
            "shap_vs_lime_top10_jaccard": overlaps[1],
            "training_seconds": seconds + refit_time,
            "peak_vram_bytes": 0,
            "peak_system_memory_bytes": peak_bytes(),
            "parameter_count": count_parameters(model),
        }
        records.append(record)
        completed.add(name)
        store_checkpoint(
            out / "latest.joblib", records=records, completed=sorted(completed)
        )
        store_checkpoint(
            folder / "models.joblib", model=model, reduced=reduced, selected=keep
        )
        print(json.dumps(record), flush=True)
    if smoke:
        (out / "preflight.json").write_text(
            json.dumps(
                {
                    "dataset": "passed",
                    "output_shape": "passed",
                    "loss": "SHAP residual verified",
                    "forward": "passed",
                    "backward": "not applicable to scikit-learn explainers",
                    "overfit": "not applicable to explanation inference",
                }
            )
        )
    finish(out, records)


if __name__ == "__main__":
    main()
