"""Publish the open snapshot and clone verified, compatible Qdrant vectors."""
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from math import hypot
from pathlib import Path
from shutil import copytree
from struct import pack
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "local-runs" / "v06-data-and-integration"
OUT.mkdir(parents=True, exist_ok=True)
CORPUS = PROJECT / "local-runs/quantumcorpus-500"
sys.path.insert(0, str(PROJECT))

from ingestion.corpus_snapshot import NAMES, publish
from ingestion.parser_runner import read_json, write_json
from ingestion.scheduler import rows
from ingestion.storage import digest, write_jsonl
from qa_generation.evidence_context import EvidenceIndex
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
from scientific_rag import dense
from scientific_rag.chunks import load_chunks

COLLECTION = "quantum_corpus_500_open"
CURATED = {"cc-by-3.0", "cc-by-4.0", "cc0-1.0"}

def totals(records):
    return {
        "works": len({r["work_id"] for r in records}),
        "versions": len({r["version_id"] for r in records}),
        "pdf_hashes": len({r["pdf_sha256"] for r in records}),
        "licenses": dict(Counter(r["effective_license_for_count"] for r in records)),
        "pages": sum(r["physical_pages"] for r in records),
        "admitted_pages": sum(r["admitted_pages"] for r in records),
        "chunks": sum(r["chunk_count"] for r in records),
        "topics": dict(Counter(r["topic"] for r in records)),
    }

def vector_bytes(values):
    return pack(f"<{len(values)}f", *values)

def build():
    source = read_json(CORPUS / "federation_manifest.json")
    register = list(rows(CORPUS / "corpus_license_register.jsonl"))
    allowed = [r for r in register if r["counted_open"]]
    assert len(register) == 531 and len(allowed) == 500
    for key in ("work_id", "version_id", "pdf_sha256", "arxiv_base_id"):
        assert len({r[key] for r in register}) == len(register), key
    assert {r["version_id"] for r in allowed} == set(source["conservative_open_version_allowlist"])
    assert all(r["effective_license_for_count"] in CURATED and r["license_reference"] for r in allowed)
    encoder = SimpleNamespace(identity=source["embedding"])
    all_rows, attributions = [], []
    datasets = {name: [] for name in NAMES}
    policy = None
    origin = {}
    checks = {}
    description = {r["version_id"]:r for r in register}
    for shard in source["index_shards"]:
        scope = shard["scope"]
        prefix = CORPUS if shard["dataset_paths_relative_to_experiment"] else Path()
        snapshot = prefix / shard["snapshot_directory"]
        path = prefix / shard["index_directory"]
        for name, key in (("chunks.jsonl","chunk_list_sha256"),("index_manifest.json","index_manifest_sha256")):
            assert digest(path/name)[0] == shard[key], (scope,name)
        index = EvidenceIndex(snapshot)
        report, chunks = load_chunks(path, index)
        original_manifest = read_json(path/"index_manifest.json")
        assert original_manifest["embedding"] == encoder.identity
        assert original_manifest["dimensions"] == dense.SIZE and original_manifest["distance"] == "Cosine"
        assert index.snapshot == shard["snapshot_id"]
        settings = {k:report[k] for k in ("schema","tokenizer","target","overlap","maximum")}
        if policy is None:
            policy = settings
        assert policy == settings
        selected = {r["version_id"] for r in allowed if r["scope"] == scope}
        assert Counter(r["version_id"] for r in chunks.values()) == {
            r["version_id"]:r["chunk_count"] for r in register if r["scope"] == scope}
        works = {index.versions[v]["work_id"] for v in selected}
        for version in {r["version_id"] for r in chunks.values()}:
            work = index.works[index.versions[version]["work_id"]]
            original = description[version]
            assert original["pdf_sha256"] == index.versions[version]["pdf_sha256"]
            attributions.append({**original,"authors":work["authors"]})
        for name in NAMES:
            for row in rows(snapshot / name):
                if (name == "works.jsonl" and row["work_id"] in works
                        or name != "works.jsonl" and row.get("version_id") in selected):
                    datasets[name].append(row)
        copied = [r for r in chunks.values() if r["version_id"] in selected]
        all_rows.extend(copied)
        origin[scope] = (path, shard["collection"], copied)
        checks[scope] = {"source_points":len(chunks),"open_points":len(copied),"snapshot":index.snapshot,
                         "chunk_list_sha256":shard["chunk_list_sha256"],
                         "index_manifest_sha256":shard["index_manifest_sha256"]}
    assert len(all_rows) == len({r["chunk_id"] for r in all_rows}) == totals(allowed)["chunks"]
    snapshot, manifest = publish(OUT/"snapshots", "quantumcorpus_500_open", datasets,
                                 {"by_scope":checks}, {"effective_licenses":sorted(CURATED),
                                 "federation_sha256":digest(CORPUS/"federation_manifest.json")[0]})
    index_dir = OUT/"index"
    index_dir.mkdir(exist_ok=True)
    index = EvidenceIndex(snapshot)
    assert len(index.papers) == len(index.versions) == len(index.works) == 500
    all_rows = [{**row,"snapshot_id":index.snapshot} for row in all_rows]
    write_jsonl(index_dir/"chunks.jsonl", all_rows)
    write_json(index_dir/"chunking_report.json", {
        **policy,"snapshot_id":index.snapshot,"chunks":len(all_rows),"chunks_sha256":digest(index_dir/"chunks.jsonl")[0]})
    chunk_report, combined = load_chunks(index_dir,index)
    expected_manifest = dense.index_manifest(encoder,chunk_report,combined,COLLECTION)
    expected_ids = {dense.point_id(row["chunk_id"]):row for row in combined.values()}
    write_json(index_dir/"index_pending.json",expected_manifest)
    with dense.open_qdrant(index_dir) as dst:
        if not dst.collection_exists(COLLECTION):
            dst.create_collection(COLLECTION,vectors_config=VectorParams(size=dense.SIZE,distance=Distance.COSINE))
        dense.validate_collection(dst,COLLECTION)
        for scope,(path,collection,wanted) in origin.items():
            ids = {dense.point_id(r["chunk_id"]):r for r in wanted}
            original_digest = sha256()
            max_drift = 0.0
            max_direction_drift = 0.0
            with TemporaryDirectory(dir=OUT) as private:
                temp = Path(private)
                copytree(path/"qdrant",temp/"qdrant")
                with dense.open_qdrant(temp) as src:
                    dense.validate_collection(src,collection)
                    assert src.count(collection,exact=True).count == checks[scope]["source_points"]
                    for batch in dense._groups(sorted(ids), 128):
                        found = {str(r.id):r for r in src.retrieve(collection,batch,with_vectors=True)}
                        assert found.keys() == set(batch)
                        points = []
                        for pid in batch:
                            item = found[pid]
                            assert item.payload == dense.payload(ids[pid],encoder)
                            dense.valid_vector(item.vector)
                            original_digest.update(vector_bytes(item.vector))
                            points.append(PointStruct(id=pid, vector=item.vector, payload=dense.payload(expected_ids[pid],encoder)))
                        dst.upsert(COLLECTION,points,wait=True)
                        for row in dst.retrieve(COLLECTION,batch,with_vectors=True):
                            original = found[str(row.id)].vector
                            norm_a, norm_b = hypot(*row.vector), hypot(*original)
                            pairs = list(zip(row.vector,original,strict=True))
                            drift = max(abs(a-b) for a,b in pairs)
                            max_direction_drift = max(max_direction_drift,max(abs(a/norm_a-b/norm_b) for a,b in pairs))
                            max_drift = max(max_drift,drift)
            assert max_direction_drift <= 1e-6, (scope,max_direction_drift)
            checks[scope].update(source_vector_float32_sha256=original_digest.hexdigest(), max_float_drift=max_drift, max_unit_direction_drift=max_direction_drift)
            print(scope, len(ids), max_drift, flush=True)
        assert len(dict(dense.inventory(dst,COLLECTION))) == len(combined)
        write_json(index_dir/"index_manifest.json",expected_manifest)
        (index_dir/"index_pending.json").unlink()
        verified_index = dense.DenseIndex(index_dir,dst,encoder,chunk_report,combined,collection=COLLECTION)
        verified = verified_index.verify_offline()
        probes = []
        for scope, (_, _, chunk_list) in origin.items():
            probe = chunk_list[len(chunk_list)//2]
            pid = dense.point_id(probe["chunk_id"])
            [point] = dst.retrieve(COLLECTION,[pid],with_vectors=True)
            for label, scope_filter in (("global",None),("version",Filter(must=[
                    FieldCondition(key="version_id",match=MatchValue(value=probe["version_id"]))]))):
                top = dst.query_points(COLLECTION,query=point.vector,query_filter=scope_filter,limit=5).points
                assert any(str(hit.id)==pid for hit in top), (scope,label)
                assert all(verified_index.expected[str(hit.id)] == hit.payload for hit in top)
                assert all(description[hit.payload["version_id"]]["counted_open"] for hit in top)
                if scope_filter:
                    assert all(hit.payload["version_id"]==probe["version_id"] for hit in top)
                probes.append({"scope":scope,"mode":label,"stored_vector_chunk":probe["chunk_id"],
                               "hits":[{"score":hit.score,**hit.payload} for hit in top]})
        excluded = next(r for r in register if not r["counted_open"])
        where = Filter(must=[FieldCondition(key="version_id",match=MatchValue(value=excluded["version_id"]))])
        assert dst.count(COLLECTION,count_filter=where,exact=True).count == 0
    write_jsonl(OUT/"corpus_attributions.jsonl",sorted(attributions,key=lambda r:r["version_id"]))
    write_json(OUT/"corpus_manifest.json",{"open":totals(allowed),"technical":totals(register),
        "data2_2":totals([r for r in register if r["scope"]=="Data-2.2"]),
        "snapshot":str(snapshot),"snapshot_id":manifest["snapshot_id"],"index":str(index_dir),
        "collection":COLLECTION,"source_register_sha256":digest(CORPUS/"corpus_license_register.jsonl")[0],
        "indexed_math_status":dict(Counter(row["math_status"] for row in all_rows))})
    write_json(OUT/"collection_integrity.json",{"collection":COLLECTION,"existing_vectors":verified,
        "embedding":encoder.identity,"shards":checks,"new_embeddings":0,"excluded_version_negative_probe":excluded["version_id"]})
    write_json(OUT/"unified_retrieval_results.json",{"stored_vector_probes":probes,"natural_query_embeddings":0})

if __name__ == "__main__":
    build()
