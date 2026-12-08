"""Local BGE-M3 dense embeddings and a snapshot-bound Qdrant index."""

from collections import Counter
from contextlib import closing, contextmanager
from importlib.metadata import version
from pathlib import Path
import math
import os
import sqlite3
import struct
from time import perf_counter
from uuid import UUID, uuid5

from ingestion.parser_runner import read_json, write_json
from ingestion.parsers.schema import fingerprint
from ingestion.storage import digest
from .chunks import TokenCounter

SIZE = 1024
BGE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
BGE_WEIGHTS_SHA256 = "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"
COLLECTION = "quantum_corpus_dense_v030"
NAMESPACE = UUID("94c4321c-0263-4157-be22-19b7791d4230")
INDEX_SCHEMA = "qresearch-rag-dense-v030.1"


def valid_vector(value):
    try:
        vector = [float(x) for x in value]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Dense vector contains a non-numeric element") from exc
    if (len(vector) != SIZE or not all(math.isfinite(x) and abs(x) <= 1.0 for x in vector)
            or not math.isclose(math.hypot(*vector), 1.0, rel_tol=0.01)):
        raise ValueError(f"Expected a finite, normalized {SIZE}-dimensional vector")
    return vector


class DenseEncoder:
    def __init__(self, model_root, device="cuda", batch_size=8):
        self.root = Path(model_root).resolve()
        if device not in {"cuda", "cpu"} or not 1 <= batch_size <= 8:
            raise ValueError("Use cpu or cuda and a batch size from 1 to 8")
        if not self.root.is_dir():
            raise FileNotFoundError("Local BAAI/bge-m3 snapshot directory is required")
        files = {}
        for name in ("config.json", "tokenizer.json", "pytorch_model.bin", "tokenizer_config.json",
                     "special_tokens_map.json", "sentencepiece.bpe.model"):
            files[name] = digest(self.root / name)[0]
        if files["pytorch_model.bin"] != BGE_WEIGHTS_SHA256 or any(self.root.glob("*.safetensors")):
            raise ValueError("Use the pinned official BAAI/bge-m3 dense weights in a dedicated directory")
        config = read_json(self.root / "config.json")
        if config.get("model_type") != "xlm-roberta" or config.get("hidden_size") != SIZE:
            raise ValueError("Expected the BGE-M3 XLM-RoBERTa dense configuration")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        import torch
        from packaging.version import Version

        if Version(torch.__version__) < Version("2.6"):
            raise RuntimeError("Pinned PyTorch weights require torch >= 2.6")

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but PyTorch has no usable CUDA device")
        self.device = "cuda:0" if device == "cuda" else "cpu"
        self.batch_size = batch_size
        self.torch = torch
        self.model = None
        self.count = TokenCounter(self.root / "tokenizer.json")
        self.identity = {
            "model": "BAAI/bge-m3",
            "revision": BGE_REVISION,
            "artifacts_sha256": files,
            "backend": "FlagEmbedding", "flagembedding": version("FlagEmbedding"),
            "transformers": version("transformers"),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "device": self.device, "precision": "fp16" if device == "cuda" else "fp32",
            "dimensions": SIZE, "modes": ["dense"], "normalized": True, "max_length": 1024,
        }
        self.stats = Counter()

    def encode(self, texts):
        if any(not text.strip() or self.count(text) + 2 > self.identity["max_length"] for text in texts):
            raise ValueError("Empty or oversized embedding input")
        start = perf_counter()
        if self.model is None:
            from FlagEmbedding import BGEM3FlagModel

            self.model = BGEM3FlagModel(
                str(self.root), use_fp16=self.device.startswith("cuda"),
                devices=[self.device], normalize_embeddings=True, trust_remote_code=False,
            )
            self.stats["model_load_seconds"] += perf_counter() - start
        start = perf_counter()
        with self.torch.inference_mode():
            result = self.model.encode(
                texts, batch_size=self.batch_size, max_length=self.identity["max_length"],
                return_dense=True, return_sparse=False, return_colbert_vecs=False,
            )["dense_vecs"]
        device = next(self.model.model.parameters()).device
        if str(device) != self.device:
            raise RuntimeError(f"Model actually used {device}; expected {self.device}")
        if device.type == "cuda":
            self.torch.cuda.synchronize(device)
        self.stats["seconds"] += perf_counter() - start
        self.stats["batches"] += 1
        self.stats["embedded_texts"] += len(texts)
        if len(result) != len(texts):
            raise ValueError("Embedding batch count changed")
        return [valid_vector(v) for v in result]

    def report(self):
        return {
            **self.identity, **self.stats, "batch_size": self.batch_size,
            "actual_device": self.device if self.stats["embedded_texts"] else None,
            "torch_peak_allocated_bytes": (
                self.torch.cuda.max_memory_allocated(self.device)
                if self.stats["embedded_texts"] and self.device.startswith("cuda") else None
            ),
        }


def point_id(chunk_id):
    return str(uuid5(NAMESPACE, chunk_id))


def cache_key(encoder, text):
    return fingerprint([encoder.identity, text])


def encode_cached(root, encoder, texts):
    keys = [cache_key(encoder, text) for text in texts]
    payload_format = f"<{SIZE}f"
    pairs = list(zip(keys, texts, strict=True))
    resolved = {}
    for offset in range(0, len(texts), encoder.batch_size):
        batch = pairs[offset:offset + encoder.batch_size]
        missing = {}
        with closing(sqlite3.connect(root / "embedding_cache.sqlite3")) as db:
            db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, payload BLOB NOT NULL)")
            for key, text in batch:
                if key in resolved:
                    encoder.stats["cache_hits"] += 1
                    continue
                row = db.execute("SELECT payload FROM vectors WHERE key=?", (key,)).fetchone()
                if row:
                    try:
                        resolved[key] = valid_vector(struct.unpack(payload_format, row[0]))
                        encoder.stats["cache_hits"] += 1
                        continue
                    except (ValueError, struct.error):
                        pass
                missing[key] = text
            if missing:
                vectors = encoder.encode(list(missing.values()))
                with db:
                    for key, vector in zip(missing, vectors, strict=True):
                        artifact = struct.pack(payload_format, *vector)
                        db.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?)", (key, artifact))
                        resolved[key] = valid_vector(struct.unpack(payload_format, artifact))
    return [resolved[key] for key in keys]


def payload(row, encoder):
    keys = ("chunk_id", "snapshot_id", "work_id", "version_id", "section",
            "page_numbers", "evidence_ids", "source_url", "math_status")
    return {**{k: row[k] for k in keys}, "embedding_key": cache_key(encoder, row["text"])}


@contextmanager
def open_qdrant(root):
    from qdrant_client import QdrantClient

    with closing(QdrantClient(path=str(root / "qdrant"))) as client:
        yield client


def validate_collection(client, collection=None):
    from qdrant_client.models import Distance

    config = client.get_collection(collection or COLLECTION).config.params.vectors
    if getattr(config, "size", None) != SIZE or getattr(config, "distance", None) != Distance.COSINE:
        raise ValueError("Qdrant collection must have 1024 dimensions and Cosine distance")


def inventory(client, collection=None):
    offset = None
    while True:
        rows, offset = client.scroll(collection or COLLECTION, offset=offset, limit=128,
                                     with_payload=True, with_vectors=False)
        for row in rows:
            yield str(row.id), row.payload
        if offset is None:
            break


def index_manifest(encoder, chunk_report, rows, collection=None):
    return {
        "schema": INDEX_SCHEMA, "collection": collection or COLLECTION, "distance": "Cosine",
        "embedding": encoder.identity, "dimensions": SIZE, "qdrant_client": version("qdrant-client"),
        "snapshot_id": chunk_report["snapshot_id"], "chunks_sha256": chunk_report["chunks_sha256"],
        "points": len(rows), "papers": len({r["version_id"] for r in rows.values()}),
    }


def build_index(root, encoder, chunk_report, rows):
    from qdrant_client.models import Distance, PointStruct, VectorParams

    if not rows:
        raise ValueError("Cannot build an empty literature index")
    manifest = index_manifest(encoder, chunk_report, rows)
    pending_path, manifest_path = root / "index_pending.json", root / "index_manifest.json"
    expected = {point_id(key): payload(row, encoder) for key, row in rows.items()}
    with open_qdrant(root) as client:
        if client.collection_exists(COLLECTION):
            validate_collection(client)
            for path in (manifest_path, pending_path):
                if path.exists() and read_json(path)["embedding"] != encoder.identity:
                    raise ValueError("Embedding identity differs; use a new run directory")
            if not (manifest_path.exists() or pending_path.exists()):
                raise ValueError("Existing collection has no trusted manifest")
        write_json(pending_path, manifest)
        if not client.collection_exists(COLLECTION):
            client.create_collection(COLLECTION, vectors_config=VectorParams(size=SIZE, distance=Distance.COSINE))
        found = dict(inventory(client))
        changed = [item for item, data in expected.items() if found.get(item) != data]
        for start in range(0, len(changed), 64):
            ids = changed[start:start + 64]
            texts = [rows[expected[item]["chunk_id"]]["text"] for item in ids]
            vectors = encode_cached(root, encoder, texts)
            client.upsert(COLLECTION, [
                PointStruct(id=item, vector=vec, payload=expected[item])
                for item, vec in zip(ids, vectors, strict=True)
            ], wait=True)
        obsolete = sorted(found.keys() - expected.keys())
        for start in range(0, len(obsolete), 64):
            client.delete(COLLECTION, obsolete[start:start + 64], wait=True)
        if dict(inventory(client)) != expected:
            raise ValueError("Qdrant persisted payloads differ from the verified chunk catalog")
        manifest["last_build"] = {"upserted": len(changed), "removed": len(obsolete),
                                  "unchanged": len(rows) - len(changed)}
        write_json(manifest_path, manifest)
        pending_path.unlink()
    return manifest


class DenseIndex:
    def __init__(self, root, client, encoder, chunk_report, rows, *, collection=None):
        self.root, self.client, self.encoder, self.rows = root, client, encoder, rows
        self.collection = collection or COLLECTION
        if (root / "index_pending.json").exists():
            raise ValueError("Unfinished index build; rerun the index command")
        if {k: v for k, v in read_json(root / "index_manifest.json").items()
                if k != "last_build"} != index_manifest(encoder, chunk_report, rows, self.collection):
            raise ValueError("Qdrant index manifest does not match the corpus and model")
        validate_collection(client, self.collection)
        if client.count(self.collection, exact=True).count != len(rows):
            raise ValueError("Index point count changed")
        self.expected = {point_id(key): payload(row, encoder) for key, row in rows.items()}

    def retrieve(self, question, *, top_k=5, filters=None, query_cache=None):
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        allowed = {"work_id", "version_id", "section", "math_status", "page_numbers"}
        if not 1 <= top_k <= 20 or set(filters or {}) - allowed:
            raise ValueError("Invalid Top-K or metadata filters")
        condition = Filter(must=[
            FieldCondition(key=key, match=MatchValue(value=value))
            for key, value in (filters or {}).items()
        ]) if filters else None
        query = encode_cached(self.root if query_cache is None else query_cache, self.encoder, [question])[0]
        points = self.client.query_points(self.collection, query=query, query_filter=condition,
                                          limit=top_k, with_payload=True).points
        found = []
        for rank, point in enumerate(points, 1):
            if not math.isfinite(point.score) or self.expected.get(str(point.id)) != point.payload:
                raise ValueError("Retrieved Qdrant payload differs from verified source")
            found.append({**self.rows[point.payload["chunk_id"]], "rank": rank, "score": point.score})
        return found

    def verify_offline(self):
        if dict(inventory(self.client, self.collection)) != self.expected:
            raise ValueError("Qdrant restore did not reproduce indexed payloads")
        for keyset in _groups(list(self.expected), 64):
            records = self.client.retrieve(self.collection, keyset, with_vectors=True)
            expected_ids = set(keyset)
            if {str(record.id) for record in records} != expected_ids:
                raise ValueError("Qdrant restore is missing indexed vectors")
            for record in records:
                valid_vector(record.vector)
        return {"points": len(self.expected), "snapshot_verified": True, "vectors_verified": True}


def _groups(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]
