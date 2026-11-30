import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NAMES = (
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
)
NUMERIC = (
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
)
BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult"


def load_adult(output):
    directory = Path("datasets/uci-adult")
    directory.mkdir(parents=True, exist_ok=True)
    parts, checksums = [], {}
    for filename, expected in (("adult.data", 32561), ("adult.test", 16281)):
        path = directory / filename
        if not path.is_file():
            temp = path.with_suffix(".partial")
            with urlopen(f"{BASE_URL}/{filename}", timeout=45) as response, temp.open(
                "wb"
            ) as stream:
                shutil.copyfileobj(response, stream)
            temp.replace(path)
        with path.open("rb") as stream:
            checksums[filename] = hashlib.file_digest(stream, "sha256").hexdigest()
        frame = pd.read_csv(
            path,
            header=None,
            names=NAMES,
            skipinitialspace=True,
            na_values="?",
            comment="|",
        )
        labels = frame.pop("income").str.strip().str.rstrip(".")
        if len(frame) != expected or set(labels) != {"<=50K", ">50K"}:
            raise ValueError(f"Unexpected split content in {filename}.")
        parts.append((frame, labels.eq(">50K").to_numpy(dtype=np.int64)))
    (output / "dataset-sha256.json").write_text(json.dumps(checksums, indent=2))
    return (*parts[0], *parts[1])


def encode(train, test):
    categorical = [column for column in train if column not in NUMERIC]
    transformer = ColumnTransformer(
        [
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                list(NUMERIC),
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )
    x_train = transformer.fit_transform(train).astype(np.float32)
    x_test = transformer.transform(test).astype(np.float32)
    assert np.isfinite(x_train).all() and np.isfinite(x_test).all()
    return x_train, x_test, transformer.get_feature_names_out(), transformer
