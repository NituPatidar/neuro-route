"""Load locally generated routing weights as inert JSON."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from backend.core.classifier import QUERY_CATEGORIES, ComplexityEstimator, valid_prediction_setting


def load_classifier(mode: str, path: Path) -> ComplexityEstimator:
    estimator = ComplexityEstimator(mode=mode)
    if mode == "rules":
        return estimator
    try:
        if path.stat().st_size > 4_000_000:
            raise ValueError("oversized routing model")
        artifact = json.loads(path.read_text(encoding="utf-8"))
        manifest = artifact["manifest"]
        if manifest["schema"] != 1 or manifest["sklearn"] != sklearn.__version__:
            raise ValueError("incompatible routing model")
        classes = manifest["labels"]
        vocabulary = artifact["vocabulary"]
        size = len(vocabulary)
        if (
            classes != sorted(QUERY_CATEGORIES) or not 1 <= size <= 3000
            or any(type(index) is not int for index in vocabulary.values())
            or sorted(vocabulary.values()) != list(range(size))
        ):
            raise ValueError("invalid vocabulary or labels")
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), vocabulary=vocabulary)
        classifier = LogisticRegression()
        vectorizer.idf_ = np.asarray(artifact["idf"], dtype=float)
        classifier.classes_ = np.asarray(classes)
        classifier.coef_ = np.asarray(artifact["coefficients"], dtype=float)
        classifier.intercept_ = np.asarray(artifact["intercepts"], dtype=float)
        classifier.n_features_in_ = size
        arrays = (vectorizer.idf_, classifier.coef_, classifier.intercept_)
        if tuple(array.shape for array in arrays) != ((size,), (len(classes), size), (len(classes),)):
            raise ValueError("invalid routing model dimensions")
        if not all(np.isfinite(array).all() for array in arrays):
            raise ValueError("nonfinite routing model parameters")
        threshold, margin = manifest["threshold"], manifest["margin"]
        if not all(valid_prediction_setting(value) for value in (threshold, margin)):
            raise ValueError("invalid routing thresholds")
        pipeline = Pipeline([("tfidf", vectorizer), ("clf", classifier)])
        pipeline.predict_proba(["local artifact validation"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        logging.getLogger(__name__).warning("Routing model unavailable or incompatible. Using rule decisions.")
        return estimator
    estimator = ComplexityEstimator(pipeline, mode=mode)
    estimator.threshold, estimator.margin = threshold, margin
    return estimator
