"""Windows-friendly entry points for the local V0.3.0 rollout."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

from ingestion.parser_runner import read_json, write_json
from ingestion.repository import corpus_lock
from ingestion.storage import write_jsonl
from llm_client import ModelError, OllamaClient
from qa_generation.evidence_context import EvidenceIndex
from qa_generation.review_feedback import AB_SNAPSHOT
from .answer import chain, debug_trace, failure
from .adaptation import adaptation
from .diagnostics import diagnose
from .benchmark import evaluate_pairs, gold_labels, prepare
from .chunks import TokenCounter, export_chunks, load_chunks
from .dense import DenseEncoder, DenseIndex, build_index, encode_cached, open_qdrant
from .evidence_first import run_evidence_first

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "local-runs" / "campaign-v030"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=ROOT / AB_SNAPSHOT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--bge-root", type=Path, help="Local BAAI/bge-m3 snapshot directory")
    parser.add_argument("--qwen-tokenizer", type=Path, help="Local Qwen3.5-9B tokenizer.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--debug", action="store_true", help="Write redacted exception frames to stderr")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("environment")
    chunk = sub.add_parser("chunks")
    chunk.add_argument("--tokenizer", type=Path, help="Embedding tokenizer.json. Default uses estimated counts.")
    chunk.add_argument("--target", type=int, default=512)
    chunk.add_argument("--overlap", type=int, default=64)
    chunk.add_argument("--maximum", type=int, default=768)
    for name in ("model-check", "index", "restore"):
        sub.add_parser(name)
    for name in ("retrieve", "ask"):
        command = sub.add_parser(name)
        command.add_argument("question")
        command.add_argument("--top-k", type=int, default=5, choices=range(1, 21))
        if name == "retrieve":
            command.add_argument("--version-id")
            command.add_argument("--work-id")
            command.add_argument("--page", type=int)
        else:
            command.add_argument("--layer", choices=("A", "B", "C"),
                                 help="A: no retrieval, B: internal cited candidate, C: verified candidate")
    diagnostic = sub.add_parser("diagnose", help="Probe Ollama or replay one archived question")
    diagnostic.add_argument("--phase", required=True,
                            choices=("probe", "context", "generation", "verification", "full"))
    diagnostic.add_argument("--replay", type=Path, help="Archive with the retrieved chunks for one question")
    diagnostic.add_argument("--draft-from", type=Path, help="Optional archived generation for verification")
    adapt = sub.add_parser("adaptation", help="Audit and retest the archived surface-code case")
    adapt.add_argument("--phase", required=True, choices=("offline", "live"))
    adapt.add_argument("--pdf", type=Path, help="Original PDF for the offline repair audit")
    bench = sub.add_parser("benchmark")
    bench.add_argument("--baseline", type=Path, default=ROOT / "data" / "baseline_qa.json")
    bench.add_argument("--limit", type=int, default=20)
    bench.add_argument("--top-k", type=int, default=5, choices=range(1, 21))
    bench.add_argument("--coverage-only", action="store_true")
    bench.add_argument("--gold", type=Path)
    return parser, parser.parse_args()


def gpu_status():
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=10,
        )
        return [{"gpu": name.strip(), "driver": driver.strip(), "total_mib": int(total), "used_mib": int(used)}
                for name, driver, total, used in (line.split(",") for line in p.stdout.splitlines() if line.strip())]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def memory_status():
    try:
        import psutil

        return {"process_rss_bytes": psutil.Process().memory_info().rss,
                "available_ram_bytes": psutil.virtual_memory().available}
    except (ImportError, OSError):
        return {}


def environment():
    versions = {}
    for package in ("torch", "FlagEmbedding", "qdrant-client", "tokenizers", "transformers", "langchain-core"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    cuda = {"actual_matmul": False}
    try:
        import torch

        cuda.update(runtime=torch.version.cuda, available=torch.cuda.is_available(), arch_list=torch.cuda.get_arch_list())
        if cuda["available"]:
            x = torch.randn(1024, 1024, device="cuda")
            y = x @ x
            torch.cuda.synchronize()
            cuda.update(actual_matmul=bool(torch.isfinite(y).all().item()), tensor_device=str(y.device),
                        device=str(torch.cuda.get_device_name(0)), capability=list(torch.cuda.get_device_capability(0)))
    except (ImportError, RuntimeError, OSError) as exc:
        cuda["error"] = type(exc).__name__
    try:
        with OllamaClient() as client:
            ollama = {"status": "reachable", **client.identity()}
    except ModelError as exc:
        ollama = {"status": "pending", "reason": str(exc)}
    return {"python": sys.version.split()[0], "packages": versions, "cuda": cuda,
            "gpu": gpu_status(), "memory": memory_status(), "ollama": ollama}


def layered_ask(args, root, *, index=None, dense=None):
    if not args.qwen_tokenizer:
        raise ValueError("--qwen-tokenizer is required")
    out = root / "evidence-first"
    out.mkdir(exist_ok=True)
    count = TokenCounter(args.qwen_tokenizer)
    with OllamaClient(timeout=180) as model:
        identity = model.identity()
        hits = [] if dense is None else dense.retrieve(args.question, top_k=args.top_k, query_cache=out)
        prediction = run_evidence_first(index, args.question, hits, count, model,
                                        layer=args.layer, debug=args.debug)
    path = out / f"ask_{args.layer}_{uuid4().hex}.jsonl"
    write_jsonl(path, [{"question": args.question, "model": identity, "snapshot_id": index.snapshot if index else None,
                        "hits": [hit["chunk_id"] for hit in hits], "prediction": prediction}])
    return {**{key: value for key, value in prediction.items() if key not in {"calls", "evidence_registry"}},
            "artifact": str(path)}


def execute(args, root):
    command = args.command
    if command == "environment":
        report = environment()
        write_json(root / "environment_report.json", report)
        return report
    if command == "model-check":
        if not args.bge_root:
            raise ValueError("--bge-root is required")
        encoder = DenseEncoder(args.bge_root, args.device, args.batch_size)
        texts = ["多轮测量怎样识别表面码的综合征？",
                 "Repeated syndrome measurements identify faults in the surface code.",
                 "Photosynthesis converts sunlight into chemical energy in leaves."]
        with corpus_lock(root / "model-check"):
            vectors = encode_cached(root, encoder, texts)
            before = encoder.stats["cache_hits"]
            repeat = encode_cached(root, encoder, texts)
        similar, unrelated = [sum(x * y for x, y in zip(vectors[0], v, strict=True)) for v in vectors[1:]]
        report = {**encoder.report(), "shape": [len(vectors), len(vectors[0])],
                  "cross_language": {"related_cosine": similar, "control_cosine": unrelated,
                                     "related_ranked_higher": similar > unrelated},
                  "exact_cache_reuse": vectors == repeat and encoder.stats["cache_hits"] - before == len(texts)}
        write_json(root / "embedding_report.json", report)
        if similar <= unrelated or not report["exact_cache_reuse"]:
            raise ValueError("BGE-M3 smoke acceptance failed")
        return report
    if command == "diagnose":
        return diagnose(args, root)
    if command == "adaptation":
        return adaptation(args, root)
    if command == "ask" and args.layer == "A":
        return layered_ask(args, root)
    index = EvidenceIndex(args.snapshot)
    if args.snapshot.resolve().is_relative_to(root):
        raise ValueError("Historical snapshots must be outside the writable campaign directory")
    if command == "chunks":
        with corpus_lock(root / "chunk-export"):
            return export_chunks(index, root, TokenCounter(args.tokenizer),
                                 target=args.target, overlap=args.overlap, maximum=args.maximum)
    if command == "benchmark":
        questions, coverage = prepare(index, args.baseline, root, args.limit)
        if args.coverage_only:
            return coverage
    report, rows = load_chunks(root, index)
    if command == "restore":
        encoder = SimpleNamespace(identity=read_json(root / "index_manifest.json")["embedding"])
        with open_qdrant(root) as client:
            outcome = DenseIndex(root, client, encoder, report, rows).verify_offline()
        write_json(root / "offline_restore_report.json", outcome)
        return outcome
    if not args.bge_root:
        raise ValueError("--bge-root is required")
    encoder = DenseEncoder(args.bge_root, args.device, args.batch_size)
    if command == "index":
        outcome = build_index(root, encoder, report, rows)
        write_json(root / "embedding_index_report.json", encoder.report())
        return outcome
    with open_qdrant(root) as client:
        dense = DenseIndex(root, client, encoder, report, rows)
        if command == "retrieve":
            filters = {"version_id": args.version_id, "work_id": args.work_id, "page_numbers": args.page}
            hits = dense.retrieve(args.question, top_k=args.top_k,
                                  filters={key: value for key, value in filters.items() if value is not None})
            write_jsonl(root / "retrieval_smoke.jsonl", [{"question": args.question, "hits": hits}])
            return {"hits": [{k: row[k] for k in ("rank", "score", "version_id", "page_numbers", "chunk_id")}
                             for row in hits]}
        if command == "ask" and args.layer:
            return layered_ask(args, root, index=index, dense=dense)
        if not args.qwen_tokenizer:
            raise ValueError("--qwen-tokenizer is required")
        count = TokenCounter(args.qwen_tokenizer)
        with OllamaClient(timeout=180) as model:
            identity = model.identity()
            if command == "ask":
                value = chain(index, dense, count, model, top_k=args.top_k, debug=args.debug).invoke(args.question)
                write_jsonl(root / "rag_smoke.jsonl", [{"question": args.question, "model": identity, **value}])
                return {k: v for k, v in value["prediction"].items() if k != "calls"}
            labels = gold_labels(args.gold, questions, index)
            return evaluate_pairs(root, index, dense, count, model, questions, coverage, labels, args.top_k)


def main():
    parser, args = arguments()
    root = args.run_root.resolve()
    if not root.is_relative_to(ROOT / "local-runs") or root == ROOT / "local-runs":
        parser.error("Run outputs require a dedicated directory under local-runs")
    root.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    resources = {"before": {**memory_status(), "gpu": gpu_status()}}
    status = "completed"
    try:
        with corpus_lock(root / "run-lock"):
            value = execute(args, root)
        print(json.dumps(value, ensure_ascii=False, indent=2))
        if value.get("status") == "error":
            status = "failed"
            return 1
    except ModelError as exc:
        status = "failed"
        value = failure({"calls": [], "citations": [], "review_status": "unreviewed"}, exc, debug=args.debug)
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return 1
    except (ImportError, ValueError, KeyError, OSError, RuntimeError) as exc:
        status = "failed"
        print(f"{args.command}: {type(exc).__name__}: {exc}", file=sys.stderr)
        if args.debug:
            debug_trace(exc, {"command": args.command})
        return 1
    finally:
        resources.update(status=status, seconds=perf_counter() - start,
                         after={**memory_status(), "gpu": gpu_status()})
        resource_root = root / "evidence-first" if args.command == "ask" and args.layer else root
        with corpus_lock(resource_root / "resource-log"):
            path = resource_root / "resource_usage.json"
            existing = read_json(path) if path.exists() else {}
            existing[args.command] = resources
            write_json(path, existing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
