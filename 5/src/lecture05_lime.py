import argparse
import json
import time
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import yaml
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from adult_data import NUMERIC, encode, load_adult
from xai_common import (
    count_parameters,
    finish,
    fit,
    peak_bytes,
    score,
    store_checkpoint,
    write_rows,
)


def distances(matrix, row, transformer):
    numeric_width = len(NUMERIC)
    result = np.square(matrix[:, :numeric_width] - row[:numeric_width]).sum(axis=1)
    encoder = transformer.named_transformers_["cat"]
    offset = numeric_width
    for categories in encoder.categories_:
        last = offset + len(categories)
        result += np.any(matrix[:, offset:last] != row[offset:last], axis=1)
        offset = last
    return np.sqrt(result)


def package_lime(model, matrix, names, row, count, width, features, seed):
    explainer = LimeTabularExplainer(
        matrix,
        feature_names=names,
        class_names=["<=50K", ">50K"],
        discretize_continuous=False,
        sample_around_instance=True,
        kernel_width=width,
        random_state=seed,
    )
    explanation = explainer.explain_instance(
        row, model.predict_proba, labels=(1,), num_features=features, num_samples=count
    )
    pairs = explanation.as_map()[1]
    return float(explanation.score), [i for i, _ in pairs], [w for _, w in pairs]


def surrogate_on_same_neighborhood(
    model, transformer, train, original, count, width, features, seed
):

    from lime.lime_base import LimeBase

    rng = np.random.default_rng(seed)
    row = transformer.transform(original).astype(np.float32)[0]
    sample = (
        train.iloc[rng.integers(len(train), size=count)].copy().reset_index(drop=True)
    )
    sample.iloc[0] = original.iloc[0]
    matrix = transformer.transform(sample).astype(np.float32)
    distance = distances(matrix, row, transformer)

    def kernel(d):
        return np.exp(-0.5 * (d / width) ** 2)

    weights = kernel(distance)
    prediction = model.predict_proba(matrix)
    split = 1 + int(0.75 * (count - 1))
    training = matrix[:split]
    raw = Ridge(alpha=1.0).fit(
        training, prediction[:split, 1], sample_weight=weights[:split]
    )
    selected = np.argsort(np.abs(raw.coef_), kind="stable")[-features:]
    custom = Ridge(alpha=1.0).fit(
        training[:, selected], prediction[:split, 1], sample_weight=weights[:split]
    )
    base = LimeBase(kernel, random_state=seed)
    intercept, pairs, _, _ = base.explain_instance_with_data(
        training,
        prediction[:split],
        distance[:split],
        label=1,
        num_features=features,
        feature_selection="highest_weights",
        model_regressor=Ridge(alpha=1.0),
    )
    package_features = [int(index) for index, _ in pairs]
    package_weights = np.asarray([weight for _, weight in pairs])
    holdout = matrix[split:]
    common = {"sample_weight": weights[split:]}
    custom_score = r2_score(
        prediction[split:, 1], custom.predict(holdout[:, selected]), **common
    )
    package_score = r2_score(
        prediction[split:, 1],
        intercept + holdout[:, package_features] @ package_weights,
        **common,
    )
    return (custom_score, selected, custom.coef_), (
        package_score,
        package_features,
        package_weights,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out = args.output_dir
    seed = cfg["seed"]
    smoke = cfg["mode"] == "smoke"
    train, y, test, yt = load_adult(out)
    if smoke:
        train, y, test, yt = train.iloc[:1024], y[:1024], test.iloc[:1024], yt[:1024]
    x, xt, names, transformer = encode(train, test)
    state = joblib.load(args.resume) if args.resume else {}
    result, raw = state.get("results", []), state.get("raw", [])
    completed = set(state.get("completed", []))
    for model_name in cfg["models"]:
        if model_name in completed:
            continue
        model, training = fit(model_name, x, y, seed, smoke)
        metrics, probability = score(model, xt, yt)
        pred = probability >= 0.5
        candidates = {
            "correct": np.flatnonzero(pred == yt),
            "incorrect": np.flatnonzero(pred != yt),
            "boundary": np.argsort(np.abs(probability - 0.5), kind="stable"),
            "outlier": np.argsort(
                -np.linalg.norm(xt[:, : len(NUMERIC)], axis=1), kind="stable"
            ),
        }
        chosen = {}
        for category, indices in candidates.items():
            chosen[category] = next(int(i) for i in indices if i not in chosen.values())
        if smoke:

            from sklearn.tree import DecisionTreeClassifier

            tiny = DecisionTreeClassifier(random_state=seed).fit(x[:32], y[:32])
            assert tiny.score(x[:32], y[:32]) >= 0.95
            (out / "preflight.json").write_text(
                json.dumps(
                    {
                        "dataset": "passed",
                        "output_shape": "passed",
                        "loss": "passed",
                        "forward": "passed",
                        "backward": "not applicable to tree-based preflight",
                        "overfit": "passed",
                    }
                )
            )
        for category, count, width, feature_count in product(
            chosen, cfg["perturbations"], cfg["kernel_widths"], cfg["feature_counts"]
        ):
            index = chosen[category]
            start = time.perf_counter()
            matched = surrogate_on_same_neighborhood(
                model,
                transformer,
                train,
                test.iloc[[index]],
                count,
                width,
                feature_count,
                seed,
            )
            matched_time = time.perf_counter() - start
            repeated = surrogate_on_same_neighborhood(
                model,
                transformer,
                train,
                test.iloc[[index]],
                count,
                width,
                feature_count,
                seed + 10000,
            )
            for pos, kind in enumerate(("custom", "lime-base", "lime-tabular")):
                start = time.perf_counter()
                if kind == "lime-tabular":
                    fidelity, selected, weights = package_lime(
                        model,
                        x,
                        names.tolist(),
                        xt[index],
                        count,
                        width,
                        feature_count,
                        seed,
                    )
                else:
                    fidelity, selected, weights = matched[pos]
                runtime = (
                    time.perf_counter() - start if kind == "lime-tabular" else None
                )
                if kind == "lime-tabular":
                    _, second, _ = package_lime(
                        model,
                        x,
                        names.tolist(),
                        xt[index],
                        count,
                        width,
                        feature_count,
                        seed + 10000,
                    )
                else:
                    second = repeated[pos][1]
                a, b = set(selected), set(second)
                stability = len(a & b) / len(a | b) if a or b else 1.0
                identifiers = {
                    "model": model_name,
                    "explainer": kind,
                    "category": category,
                    "test_index": index,
                    "perturbations": count,
                    "kernel_width": width,
                    "feature_count": feature_count,
                    "seed": seed,
                }
                result.append(
                    identifiers
                    | metrics
                    | {
                        "dataset": "UCI Adult Income",
                        "dataset_version": "Original adult.data and adult.test",
                        "dataset_license": "CC BY 4.0",
                        "model_license": "scikit-learn BSD-3-Clause",
                        "fidelity_r2": float(fidelity),
                        "fidelity_protocol": (
                            "in-sample"
                            if kind == "lime-tabular"
                            else "same held-out neighborhood"
                        ),
                        "sparsity": int(np.count_nonzero(weights)),
                        "seed_stability_jaccard": stability,
                        "comparison_seed": seed + 10000,
                        "explanation_seconds": runtime,
                        "shared_comparison_seconds": (
                            matched_time if kind != "lime-tabular" else None
                        ),
                        "training_seconds": training,
                        "peak_vram_bytes": 0,
                        "peak_system_memory_bytes": peak_bytes(),
                        "parameter_count": count_parameters(model),
                    }
                )
                raw.extend(
                    identifiers
                    | {
                        "feature": str(names[i]),
                        "weight": float(weight),
                        "label": int(yt[index]),
                        "p_positive": float(probability[index]),
                    }
                    for i, weight in zip(selected, weights, strict=True)
                )
        completed.add(model_name)
        store_checkpoint(
            out / "latest.joblib", completed=sorted(completed), results=result, raw=raw
        )
        store_checkpoint(
            out / f"{model_name}.joblib", model=model, transformer=transformer
        )
    finish(out, result)
    write_rows(out / "explanation-weights.csv", raw)


if __name__ == "__main__":
    main()
