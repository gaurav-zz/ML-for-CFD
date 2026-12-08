"""Load the inference arrays from the historical CPU Huber checkpoint."""

from functools import lru_cache
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.models.torch_mlp import RAW_FEATURE_NAMES, TorchMLPRegressor


RUN_ID = "20261018T115938507650Z"
SOURCE_SHA256 = "5bfc9c3e0861bea3ce5f67cd1979c3141cc1d924993e6bf26bb7cbe7830e0d08"
BUNDLE_PATH = Path(__file__).with_name("pinned_huber.npz")
BUNDLE_SHA256 = "dbfe2a9c3bd10e0756c8a21b4e5f65cd6bcf55aaafd296f644e4a21b2ccf152b"


@lru_cache(maxsize=1)
def geometry_ranges():
    """Float32 extrema across the 572 fitted geometries and their model reflections."""
    with Path(__file__).with_name("training_geometry_ranges.csv").open(newline="") as stream:
        return {r["feature"]: (np.float32(r["min"]), np.float32(r["max"])) for r in csv.DictReader(stream)}


def outside_geometry_ranges(features):
    return [name for name, (lo, hi) in geometry_ranges().items() if not lo <= np.float32(features[name]) <= hi]


@lru_cache(maxsize=1)
def load_pinned_model():
    contents = BUNDLE_PATH.read_bytes()
    if hashlib.sha256(contents).hexdigest() != BUNDLE_SHA256:
        raise ValueError("The bundled CPU Huber weights failed their SHA-256 check.")
    with np.load(io.BytesIO(contents), allow_pickle=False) as arrays:
        model = TorchMLPRegressor(device="cpu")
        model.feature_names_in_ = arrays["feature_names"]
        if tuple(model.feature_names_in_) != RAW_FEATURE_NAMES:
            raise ValueError("The pinned model and current geometry feature order differ.")
        model.n_features_in_ = len(model.feature_names_in_)
        model.n_outputs_ = len(model.target_names)
        model.symmetry_ = True
        model.reflection_signs_ = arrays["reflection_signs"]
        model.target_signs_ = arrays["target_signs"]
        model.input_scaler_, model.target_scaler_ = StandardScaler(), StandardScaler()
        for key, scaler in (("input", model.input_scaler_), ("target", model.target_scaler_)):
            scaler.mean_, scaler.scale_ = arrays[key + "_mean"], arrays[key + "_scale"]
        layers = range(len(model.hidden_layers) + 1)
        model.coefs_ = [arrays[f"weight_{i}"] for i in layers]
        model.intercepts_ = [arrays[f"bias_{i}"] for i in layers]
    return model


def export_arrays(checkpoint, destination):
    """Reproduce the data-only bundle from the exact archived joblib, into a new file."""
    import joblib

    contents = Path(checkpoint).read_bytes()
    if hashlib.sha256(contents).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the original pinned CPU Huber checkpoint.")
    model = joblib.load(io.BytesIO(contents))
    arrays = {"feature_names": model.feature_names_in_.astype(str),
              "reflection_signs": model.reflection_signs_, "target_signs": model.target_signs_}
    for key, scaler in (("input", model.input_scaler_), ("target", model.target_scaler_)):
        arrays[key + "_mean"], arrays[key + "_scale"] = scaler.mean_, scaler.scale_
    for i, (weight, bias) in enumerate(zip(model.coefs_, model.intercepts_)):
        arrays[f"weight_{i}"], arrays[f"bias_{i}"] = weight, bias
    with Path(destination).open("xb") as stream:
        np.savez_compressed(stream, **arrays)
