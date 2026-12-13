"""BM25 over admitted PDF chunks, fused with the existing Qdrant ranking."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

from .query_rewrite import QueryRewriter
from .rerank import LocalReranker, prepare

FILTERS = {"work_id", "version_id", "section", "math_status", "page_numbers"}
WORD = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]", re.I)


@dataclass(frozen=True)
class RetrievalConfig:
    mode: str = "hybrid"
    dense_top_k: int = 20
    sparse_top_k: int = 20
    rrf_k: int = 60
    candidates: int = 20
    rewrites: int = 0
    reranker: str | None = None
    context_optimization: bool = False
    feedback: bool = False
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    dense_anchor_count: int = 0
    evidence_packing: str = "p0"

    def __post_init__(self):
        if (self.mode not in {"dense", "hybrid"} or any(type(v) is not int or not 1 <= v <= 20
                for v in (self.dense_top_k, self.sparse_top_k, self.candidates))
                or type(self.rrf_k) is not int or self.rrf_k < 1
                or type(self.rewrites) is not int or not 0 <= self.rewrites <= 2
                or type(self.dense_anchor_count) is not int
                or not 0 <= self.dense_anchor_count <= min(self.dense_top_k, self.candidates)
                or self.evidence_packing not in {"p0", "p1", "p2"}
                or any(type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0
                       for weight in (self.dense_weight, self.sparse_weight))):
            raise ValueError("Invalid retrieval mode, ranking limits or rewrite count")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(path.read_text(encoding="utf-8")))


class BM25:
    def __init__(self, catalog, index):
        self.rows, self.lengths, self.postings = {}, {}, defaultdict(list)
        for row in catalog.values():
            if row["version_id"] not in index.papers or not row["refs"] or any(
                index.evidence.get(ref.get("parent_evidence_id", ref["evidence_id"]), {}).get("evidence_scope") != "pdf_text"
                for ref in row["refs"]
            ):
                continue
            chunk = row["chunk_id"]
            terms = Counter(WORD.findall(row["text"].casefold()))
            self.rows[chunk] = row
            self.lengths[chunk] = sum(terms.values())
            for term, frequency in terms.items():
                self.postings[term].append((chunk, frequency))
        self.average = sum(self.lengths.values()) / max(1, len(self.rows)) or 1

    def search(self, query, limit, filters):
        scores = defaultdict(float)
        for term in sorted(set(WORD.findall(query.casefold()))):
            postings = self.postings.get(term, ())
            idf = math.log1p((len(self.rows) - len(postings) + 0.5) / (len(postings) + 0.5))
            for chunk, tf in postings:
                row = self.rows[chunk]
                if any((value not in row[key] if key == "page_numbers" else row.get(key) != value)
                       for key, value in filters.items()):
                    continue
                normalization = 1.2 * (0.25 + 0.75 * self.lengths[chunk] / self.average)
                scores[chunk] += idf * 2.2 * tf / (tf + normalization)
        return [self.rows[chunk] for chunk in sorted(scores, key=lambda chunk: (-scores[chunk], chunk))[:limit]]


def reciprocal_rank(lists, k, limit, *, weights=None):
    scores, chunks = defaultdict(float), {}
    weights = [1.0] * len(lists) if weights is None else weights
    for rows, weight in zip(lists, weights, strict=True):
        seen = set()
        for rank, row in enumerate(rows, 1):
            chunk = row["chunk_id"]
            if chunk not in seen:
                scores[chunk] += weight / (k + rank)
                chunks.setdefault(chunk, row)
                seen.add(chunk)
    ordered = sorted(scores, key=lambda chunk: (-scores[chunk], chunk))[:limit]
    return [{**chunks[chunk], "score": scores[chunk]} for chunk in ordered]


class RetrievalPipeline:
    def __init__(self, config, dense, catalog, index, *, cache=None, sparse=None, rewriter=None, scorer=None):
        self.config, self.dense, self.cache = config, dense, cache
        self.sparse = sparse if sparse is not None else BM25(catalog, index) if config.mode == "hybrid" else None
        self.rewriter = rewriter if rewriter is not None else QueryRewriter()
        self.scorer = scorer if scorer is not None else LocalReranker(Path(config.reranker)) if config.reranker else None

    def retrieve(self, question, *, filters=None, feedback_query=None, broaden=False):
        filters = filters or {}
        if set(filters) - FILTERS:
            raise ValueError("Unsupported Chunk filter")
        config = self.config
        focus_original = broaden and feedback_query == question
        queries = self.rewriter.queries(question, config.rewrites) if config.rewrites and not focus_original else (question,)
        if feedback_query and feedback_query not in queries:
            queries = (*queries, feedback_query)
        dense_k = 20 if broaden else config.dense_top_k
        lists, weights = [], []
        for query in queries:
            lists.append(self.dense.retrieve(query, top_k=dense_k, filters=filters, query_cache=self.cache))
            weights.append(config.dense_weight)
            if self.sparse is not None:
                lists.append(self.sparse.search(query, config.sparse_top_k, filters))
                weights.append(config.sparse_weight)
        if len(lists) == 1:
            rows = lists[0][:config.candidates]
        else:
            rows = reciprocal_rank(lists, config.rrf_k, config.candidates + config.dense_anchor_count, weights=weights)
        rows = prepare(question, rows, self.scorer, diversify=config.context_optimization)
        if config.dense_anchor_count:
            anchors = lists[0][:config.dense_anchor_count]
            anchor_ids = {row["chunk_id"] for row in anchors}
            supplements = [row for row in rows if row["chunk_id"] not in anchor_ids]
            rows = [{**row, "context_anchor": True} for row in anchors] + supplements[:config.candidates - len(anchors)]
        dense_ranks = {row["chunk_id"]: rank for rank, row in enumerate(lists[0], 1)}
        return [{**row, "rank": rank, **({"context_priority": rank <= 5} if config.context_optimization else {}),
                 **({"evidence_packing": config.evidence_packing, "original_dense_rank": dense_ranks.get(row["chunk_id"])}
                    if config.evidence_packing != "p0" else {})}
                for rank, row in enumerate(rows, 1)]
