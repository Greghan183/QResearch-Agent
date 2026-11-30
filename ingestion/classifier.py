"""Explainable integer scoring for overlapping research topics."""
from collections import Counter
from hashlib import sha256
import re
import unicodedata

from .models import json_text

RULE_VERSION = "1.0"
RULES = {
    "QEC_CORE": (5, (
        "quantum error correction", "quantum error correcting", "quantum error code",
        "quantum error correcting codes", "qec", "surface code",
    )),
    "QSV_CORE": (5, (
        "quantum subspace verification", "subspace verification", "code subspace verification",
        "verification of quantum subspaces",
    )),
    "STATE_VERIFICATION": (3, ("quantum state verification", "verification of quantum states")),
    "FAULT_TOLERANCE": (3, ("fault tolerant", "fault tolerance")),
    "SURFACE_CODE": (3, ("surface code", "surface codes")),
    "QUANTUM_LDPC": (3, ("qldpc", "quantum ldpc", "quantum low density parity check")),
    "ERROR_DECODING": (3, ("decoder", "decoders", "decoding", "pre decoding", "syndrome decoding")),
    "QUANTUM_TOMOGRAPHY": (2, ("tomography", "classical shadow", "classical shadows")),
    "RELATED": (2, ("fidelity estimation", "stabilizer codes", "state certification", "shadow overlap")),
}
DEFAULTS = {
    "label_weights": {label: weight for label, (weight, _) in RULES.items()},
    "keyword_weights": {}, "title_multiplier": 2, "abstract_multiplier": 1,
    "quant_ph_bonus": 1, "low_threshold": 3,
}


def normalize(text):
    text = unicodedata.normalize("NFKC", text or "").casefold()
    return " " + re.sub(r"[\W_]+", " ", text).strip() + " "


class Classifier:
    def __init__(self, overrides=None):
        overrides = {} if overrides is None else overrides
        if not isinstance(overrides, dict) or set(overrides) - set(DEFAULTS):
            raise ValueError("Invalid classification configuration keys")
        self.config = {**DEFAULTS, **overrides}
        for key, allowed in (
            ("label_weights", set(RULES)),
            ("keyword_weights", {term for _, terms in RULES.values() for term in terms}),
        ):
            weights = self.config[key]
            if not isinstance(weights, dict) or set(weights) - allowed:
                raise ValueError(f"Invalid {key}")
            self.config[key] = {**DEFAULTS[key], **weights}
        weights = [
            *self.config["keyword_weights"].values(), *self.config["label_weights"].values(),
            *(self.config[key] for key in DEFAULTS if not key.endswith("weights")),
        ]
        if any(type(weight) is not int or not 0 <= weight <= 100 for weight in weights):
            raise ValueError("Classification weights and thresholds must be integers from 0 to 100")
        self.signature = sha256(json_text(self.config).encode()).hexdigest()

    def classify(self, paper):
        fields = {field: normalize(paper.get(field)) for field in ("title", "abstract")}
        matches = []
        labels = []
        score = 0
        for label, (_, terms) in RULES.items():
            label_matches = []
            for field, value in fields.items():
                for term in sorted(terms, key=lambda item: (-len(item), item)):
                    phrase = normalize(term)
                    if phrase not in value:
                        continue
                    if any(m["field"] == field and phrase in normalize(m["keyword"]) for m in label_matches):
                        continue
                    weight = self.config["keyword_weights"].get(term, self.config["label_weights"][label])
                    points = weight * self.config[f"{field}_multiplier"]
                    if points:
                        label_matches.append({"label": label, "field": field, "keyword": term, "points": points})
            if label_matches:
                labels.append(label)
                matches.extend(label_matches)
                score += max(hit["points"] for hit in label_matches)
        if "quant-ph" in paper.get("categories", []) and matches:
            score += self.config["quant_ph_bonus"]
        if score < self.config["low_threshold"] or not labels:
            labels.append("LOW_RELEVANCE")
        elif not {"QEC_CORE", "QSV_CORE"}.intersection(labels) and "RELATED" not in labels:
            labels.append("RELATED")
        return {
            "relevance_labels": sorted(labels), "relevance_score": score, "matched_keywords": matches,
            "reason": "规则短语命中，按标签最高命中权重计分" if matches else "未检出规则短语",
            "rule_version": RULE_VERSION, "config_hash": self.signature,
        }


def classify_repository(repo, classifier):
    all_results = [(paper["version_id"], classifier.classify(paper)) for paper in repo.versions(False)]
    repo.set_relevance(all_results)
    latest = [paper["relevance"]["relevance_labels"] for paper in repo.versions()]
    distribution = Counter(label for labels in latest for label in labels)
    return {"classified_versions": len(all_results), "label_counts": dict(sorted(distribution.items()))}
