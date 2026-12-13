"""Deterministic retrieval-only terminology expansion."""

import json
import re
from functools import lru_cache
from pathlib import Path

GLOSSARY = Path(__file__).resolve().parents[1] / "qa_generation/resources/quantum_glossary.json"
TERMS = {
    "quantum error correction": ("量子纠错", "QEC"),
    "quantum subspace verification": ("量子子空间验证", "QSV"),
    "quantum state verification": ("量子态验证",),
    "stabilizer code": ("稳定子码",),
    "spectral gap": ("谱隙",),
    "Calderbank Shor Steane": ("CSS",),
    "positive operator valued measure": ("POVM",),
    "belief propagation": ("置信传播", "BP"),
    "surface code": ("表面码",),
    "Greenberger Horne Zeilinger state": ("GHZ", "GHZ 态"),
    "fidelity estimation": ("保真度估计", "保真度"),
    "divide and conquer": ("分治",),
    "low density parity check": ("LDPC", "低密度奇偶校验"),
}


class QueryRewriter:
    def __init__(self, glossary=GLOSSARY):
        try:
            with glossary.open(encoding="utf-8") as source:
                terms = json.load(source)
            if not isinstance(terms, dict):
                raise ValueError("Invalid glossary format")
            self.terms = {**{key: tuple(value) for key, value in terms.items()
                             if isinstance(value, list) and all(isinstance(alias, str) and alias for alias in value)}, **TERMS}
        except (OSError, ValueError, TypeError):
            self.terms = {}

    @lru_cache(maxsize=256)
    def queries(self, question, maximum=2):
        found = []
        for canonical, aliases in self.terms.items():
            forms = (canonical, *aliases)
            if any(re.search(rf"(?<![A-Za-z0-9]){re.escape(form)}(?![A-Za-z0-9])", question, re.I)
                   if form.isascii() else form in question for form in forms):
                found.append((canonical, next((form for form in forms if form.isascii() and form.isupper()), None)))
        full = " ".join(canonical for canonical, _ in found)
        short = " ".join(abbreviation or canonical for canonical, abbreviation in found)
        additions = [f"{question}\n{terms}" for terms in dict.fromkeys((full, short)) if terms]
        return (question, *additions[:maximum])
