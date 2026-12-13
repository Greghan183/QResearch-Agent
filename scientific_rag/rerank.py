"""Optional local cross-encoder and source-preserving context preparation."""

import math
import re


class LocalReranker:
    def __init__(self, model_root, device="cpu"):
        if not model_root.is_dir():
            raise FileNotFoundError(f"Local reranker missing: {model_root}")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(model_root, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_root, local_files_only=True)
        self.model.to(device).eval()

    def __call__(self, question, rows):
        scores = []
        with self.torch.inference_mode():
            for start in range(0, len(rows), 4):
                texts = [row["text"] for row in rows[start:start + 4]]
                inputs = self.tokenizer([question] * len(texts), texts, padding=True, truncation="only_second",
                                        max_length=1024, return_tensors="pt").to(self.device)
                scores.extend(self.model(**inputs).logits.flatten().cpu().tolist())
        return scores


def prepare(question, rows, scorer=None, *, diversify=False):
    if scorer is not None and rows:
        scores = [float(score) for score in scorer(question, rows)]
        if len(scores) != len(rows) or not all(math.isfinite(score) for score in scores):
            raise ValueError("Invalid reranker scores")
        rows = [row for _, row in sorted(zip(scores, rows), key=lambda pair: -pair[0])]
    if not diversify:
        return rows
    kept, signatures, seen = [], [], set()
    for row in rows:
        spans = {ref["evidence_id"] for ref in row["refs"]}
        version = row["version_id"]
        if any(version == paper and spans and len(spans & previous) / len(spans | previous) >= 0.85
               for paper, previous in signatures):
            continue
        signatures.append((version, spans))
        # Prefer each paper's top candidate once, keeping the subsequent relevance order.
        kept.append((version in seen, row))
        seen.add(version)
    return [merge_condition_groups(row) for _, row in sorted(kept, key=lambda item: item[0])]


CONDITION = re.compile(r"\b(?:assume|assuming|provided that|under the assumption|suppose|if)\b", re.I)


def merge_condition_groups(row):
    """Keep a short hypothesis and its adjacent sentence in one evidence group."""
    sizes, refs = row["unit_sizes"], row["refs"]
    merged, offset = [], 0
    for i, size in enumerate(sizes):
        group = refs[offset:offset + size]
        if i and sizes[i - 1] == 1 and size == 1 and merged[-1] == 1:
            previous, current = refs[offset - 1], group[0]
            if (previous["page_number"] == current["page_number"]
                    and previous["artifact_sha256"] == current["artifact_sha256"]
                    and 0 <= current["char_start"] - previous["char_end"] <= 1
                    and len(previous["text"]) + len(current["text"]) <= 440
                    and CONDITION.search(previous["text"])):
                merged[-1] = 2
                offset += size
                continue
        merged.append(size)
        offset += size
    return {**row, "unit_sizes": merged}
