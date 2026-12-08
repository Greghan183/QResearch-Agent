"""Freeze and run a separately authorized, single-attempt routing benchmark."""

import argparse
from pathlib import Path
from time import perf_counter

from ingestion.parser_runner import read_json, write_json
from ingestion.repository import corpus_lock
from ingestion.storage import digest
from llm_client import ModelError, OllamaClient
from .research_agent import CAMPAIGN, ROOT, active_assets, local_tools
from .research_tools import normalized
from .router import TaskIntent, execute_route, recognize_route

FIXTURE = ROOT / "tests" / "fixtures" / "rc04_routes.json"
CAP = {"routing": 8, "generation": 0, "verification": 0, "retries": 0}


def freeze(folder):
    snapshot, index_root = active_assets()
    acceptance = read_json(CAMPAIGN / "acceptance_manifest.json")
    cases = read_json(FIXTURE)
    if len(cases) != CAP["routing"] or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Expected eight unique frozen routing cases")
    if snapshot.name != acceptance["snapshot_id"]:
        raise ValueError("Expected the frozen Data-2.2 snapshot")
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "cases.json", cases)
    manifest = {"budget": CAP, "snapshot": str(snapshot), "index": str(index_root),
                "index_manifest_sha256": digest(index_root / "index_manifest.json")[0],
                "cases_sha256": digest(folder / "cases.json")[0], "model": acceptance["model"],
                "router_sha256": digest(Path(__file__).with_name("router.py"))[0],
                "runner_sha256": digest(Path(__file__))[0]}
    write_json(folder / "manifest.json", manifest)
    return digest(folder / "manifest.json")[0]


def score(case, outcome):
    expected = case["expected"]
    plan, intent = outcome.get("plan", {}), outcome.get("intent", {})

    def fields_match(fields):
        return (fields.get("paper_ids") == expected["paper_ids"] and fields.get("page") == expected.get("page")
                and normalized(expected.get("query_contains")) in normalized(fields.get("search_query")))

    return {"task_correct": intent.get("task_type") == expected["task_type"],
            "model_parameters_match": bool(intent) and fields_match(intent),
            "validated_parameters_match": bool(plan) and fields_match(plan) and not plan.get("errors")
            and plan.get("missing_parameters") == expected["missing_parameters"],
            "ready_as_expected": outcome["status"] == ("needs_parameters" if expected["missing_parameters"] else "ready")}


def summarize_tool(output, versions):
    overview = {"versions": versions}
    if "matches" in output:
        overview.update(matches=len(output["matches"]), top_titles=[row.get("title", row.get("qa_id"))
                                                                      for row in output["matches"][:2]])
    if "registry" in output:
        overview.update(hits=len(output["hits"]), registry=len(output["registry"]),
                        source_versions=sorted({source["version_id"] for entry in output["registry"]
                                                for source in entry["sources"]}))
    if "pdf_url" in output:
        overview.update(pdf_url=output["pdf_url"], page=output["page"], admitted_text=output["admitted_text"])
    return overview


def run(folder):
    manifest_file = folder / "manifest.json"
    manifest = read_json(manifest_file)
    approval = read_json(folder / "approval.json")
    if (approval.get("manifest_sha256") != digest(manifest_file)[0] or not approval.get("approved_reply")
            or approval.get("budget") != CAP or manifest["budget"] != CAP):
        raise ValueError("Explicit routing authorization must match the frozen manifest")
    cases_file = folder / "cases.json"
    snapshot, index_root = active_assets()
    if (str(snapshot) != manifest["snapshot"] or str(index_root) != manifest["index"]
            or digest(index_root / "index_manifest.json")[0] != manifest["index_manifest_sha256"]
            or digest(cases_file)[0] != manifest["cases_sha256"]
            or digest(Path(__file__).with_name("router.py"))[0] != manifest["router_sha256"]
            or digest(Path(__file__))[0] != manifest["runner_sha256"]):
        raise ValueError("Authorized inputs changed since freeze")

    ledger_path = folder / "routing_ledger.json"
    finished = []
    with corpus_lock(folder):
        if ledger_path.exists():
            raise ValueError("This routing authorization already has a ledger; no retries are permitted")
        with (local_tools(snapshot, index_root, folder, needs_dense=True) as tools,
              OllamaClient(timeout=90) as model):
            identity = model.identity()
            if identity != manifest["model"]:
                raise ValueError("Installed model identity differs from the frozen routing budget")
            ledger = {"maximum": CAP, "model": identity, "manifest_sha256": approval["manifest_sha256"], "requests": []}
            write_json(ledger_path, ledger)
            for case in read_json(cases_file):
                entry = {"case": case["id"], "phase": "routing", "state": "RESERVED"}
                if len(ledger["requests"]) >= CAP["routing"]:
                    raise ValueError("Routing budget exhausted")
                ledger["requests"].append(entry)
                write_json(ledger_path, ledger)
                started = perf_counter()
                result = recognize_route(case["input"], tools.index, tools.count, model)
                result["wall_seconds"] = perf_counter() - started
                result.update(case=case["id"], expected=case["expected"], scoring=score(case, result))
                outcome_path = folder / f"{case['id']}.json"
                write_json(outcome_path, result)
                entry.update(attempted=result["model_requests"], state="DELIVERED" if "response" in result else "FAILED",
                             receipt_sha256=digest(outcome_path)[0])
                write_json(ledger_path, ledger)
                finished.append(result)
                print(case["id"], result["status"], result["scoring"], flush=True)

            # Tool smoke tests run after all model calls, in the offline deterministic dispatcher.
            for result in finished:
                if result["status"] != "ready" or not result["scoring"]["task_correct"]:
                    continue
                try:
                    output, versions = execute_route(result["question"], TaskIntent.model_validate(result["intent"]),
                                                     tools, confirmed=True)
                    result["offline_tool"] = summarize_tool(output, versions)
                except (ValueError, KeyError, RuntimeError, OSError, ModelError) as exc:
                    result["offline_tool_error"] = {"type": type(exc).__name__, "reason": str(exc)}

    responses = [item["response"] for item in finished if "response" in item]
    summary = {"cases": finished, "model": ledger["model"], "routing_requests": sum(row["attempted"] for row in ledger["requests"]),
               "generation_requests": 0, "verification_requests": 0, "retries": 0,
               "input_tokens": sum(row.get("input_tokens") or 0 for row in responses),
               "output_tokens": sum(row.get("output_tokens") or 0 for row in responses),
               "model_seconds": sum(row.get("elapsed_seconds") or 0 for row in responses)}
    write_json(folder / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.phase == "freeze":
        print(freeze(args.output))
    else:
        run(args.output)


if __name__ == "__main__":
    main()
