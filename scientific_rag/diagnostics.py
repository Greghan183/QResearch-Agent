"""Small Ollama probes and verified, embedding-free replay of one archived question."""

import json
import math

from jsonschema import ValidationError

from ingestion.storage import write_jsonl
from llm_client import ModelError, OllamaClient
from qa_generation.admission import answer_units
from qa_generation.evidence_context import EvidenceIndex
from qa_generation.quality import parse_response
from qa_generation.review_feedback import read_jsonl
from qa_generation.validation_fix import verifier_schema, verify_messages
from .answer import (DRAFT, OUTPUT, CONTEXT, answer, call_model, candidate_schema, context_documents, failure,
                     messages, tokens, verification_budget)
from .chunks import TokenCounter, load_chunks


def last_record(path):
    rows = read_jsonl(path)
    if not rows:
        raise ValueError("The diagnostic archive has no records")
    return rows[-1]


def replay_hits(record, catalog):
    rows, seen = [], set()
    for rank, hit in enumerate(record["hits"], 1):
        key = hit["chunk_id"]
        score = hit.get("score")
        base = catalog.get(key)
        if (base is None or key in seen or hit["rank"] != rank
                or type(score) not in (int, float) or not math.isfinite(score)
                or base != {key: value for key, value in hit.items() if key not in {"rank", "score"}}):
            raise ValueError("Archived retrieval differs from the verified chunk catalog")
        seen.add(key)
        rows.append({**base, "rank": rank, "score": score})
    return rows


def saved_draft(record):
    for call in record["prediction"]["calls"]:
        if call["role"] == "generate" and call["status"] == "parsed":
            raw = {"done": True, "done_reason": call.get("done_reason"), "text": call["raw_output"]}
            schema = candidate_schema(20) if "evidence_signal" in json.loads(raw["text"]) else DRAFT
            return parse_response(raw, schema)
    raise ValueError("No successful generation response is present in the diagnostic archive")


def probe(count, client, debug):
    prompt = [{"role": "system", "content": "这是本机接口连通性测试。按规定的 JSON 格式输出状态 answer。"},
              {"role": "user", "content": "请用一个短句用中文回报模型已响应。"}]
    result = {"calls": [], "status": "ok"}
    try:
        result["structured_result"] = call_model(client, count, prompt, DRAFT, result["calls"], "generate")
    except (ModelError, ValidationError, ValueError) as exc:
        return failure(result, exc, debug=debug)
    return result


def diagnose(args, root):
    if not args.qwen_tokenizer:
        raise ValueError("--qwen-tokenizer is required")
    count = TokenCounter(args.qwen_tokenizer)
    if args.phase == "probe":
        with OllamaClient(timeout=180) as client:
            result = probe(count, client, args.debug)
        record = {"prediction": result}
    else:
        archived = last_record(args.replay or root / "rag_smoke.jsonl")
        index = EvidenceIndex(args.snapshot)
        _, catalog = load_chunks(root, index)
        hits = replay_hits(archived, catalog)
        question = archived["question"]
        record = {"question": question, "hits": hits}
        draft = None
        if args.phase in {"verification", "context"}:
            source = last_record(args.draft_from) if args.draft_from else archived
            if source["question"] != question or replay_hits(source, catalog) != hits:
                raise ValueError("Generation receipt and archived retrieval are from different cases")
            draft = saved_draft(source)
        if args.phase == "context":
            docs = context_documents(question, hits, count)
            units = answer_units(draft["answer"])
            slots = [group for doc in docs for group in doc.metadata["groups"]]
            result = {
                "status": "ok", "retained_chunks": [doc.metadata["chunk_id"] for doc in docs],
                "context_limit": CONTEXT, "answer_units": len(units), "verifier_slots": len(slots),
                "generation_input_tokens_counted": tokens(count, messages(question, docs)),
                "generation_output_budget": OUTPUT,
                "verification_input_tokens_counted": tokens(
                    count, verify_messages({"question": question, "answer": draft["answer"]}, units, slots)
                ),
                "verification_schema_tokens_counted": count(
                    json.dumps(verifier_schema(len(units), len(slots)), ensure_ascii=False)
                ),
                "verification_output_budget": verification_budget(len(units)),
            }
        else:
            with OllamaClient(timeout=180) as client:
                result = answer(index, question, hits, count, client, debug=args.debug, draft=draft,
                                draft_only=args.phase == "generation")
    record["prediction"] = result
    write_jsonl(root / f"model_diagnostic_{args.phase}.jsonl", [record])
    return {**result, "calls": [{k: v for k, v in call.items() if k != "raw_output"}
                                for call in result.get("calls", [])]}
