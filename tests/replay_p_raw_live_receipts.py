"""Replay the frozen four-case live receipts without a model or network client."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

from replay_p_raw_archive import ArchiveClient, EvidenceIndex, TokenCounter, p_raw, plan_question, DEFAULT_TOKENIZER
from scientific_rag.research_agent import _release_result


class VerificationBoundary(Exception):
    """The original run stopped before issuing V0, so no V0 receipt exists."""


class CaptureClient(ArchiveClient):
    def structured(self, messages, schema, **options):
        if self.calls and not self.responses:
            self.calls.append(json.loads(messages[1]["content"]))
            raise VerificationBoundary
        return super().structured(messages, schema, **options)


class FrozenV0Client(ArchiveClient):
    def __init__(self, generation, verification, request):
        super().__init__(generation, verification)
        self.request = request

    def structured(self, messages, schema, **options):
        if self.calls:
            assert {"messages": messages, "schema": schema, "options": options} == self.request
        return super().structured(messages, schema, **options)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(path, digest):
    assert sha256(path.read_bytes()).hexdigest() == digest, path


def capture(index, plan, registry, count, receipt):
    client = CaptureClient(receipt)
    try:
        p_raw.run(index, plan, registry, count, client)
    except VerificationBoundary:
        assert len(client.calls) == 2
        return client.calls[1]
    raise AssertionError("Original candidate did not reach the V0 request boundary")


def replay_verified_c08(folder, frozen_run, generation_path, index, plan, registry, count, generation):
    for name, digest in read(folder / "SHA256SUMS.json").items():
        verify(folder / name, digest)
    freeze = read(folder / "FREEZE.json")
    verify(generation_path, freeze["generation_receipt_sha256"])
    verify(folder / "verification.request.json", freeze["request_sha256"])
    assert freeze["frozen_case_sha256"] == frozen_run["frozen_cases_sha256"]["C08"]
    assert freeze["snapshot_id"] == index.snapshot and freeze["tokenizer"] == count.identity
    request = read(folder / "verification.request.json")
    verification = read(folder / "verification.response.json")
    prior = read(folder / "result.json")
    assert prior["verification_requests"] == 1 and prior["published"]["status"] == "partial"
    client = FrozenV0Client(generation, verification, request)
    raw, public = p_raw.run(index, plan, registry, count, client)
    assert len(client.calls) == 2 and not client.responses
    assert raw["verification"] == prior["candidate_gate"]["verification"]
    assert public["status"] == "answer" and public["reason"] is None
    assert public["answer"] == prior["published"]["answer"] and public["citations"] == prior["published"]["citations"]
    assert set(public["claims_by_version"]) == set(plan.versions)
    assert public["comparison"]["link_required"] is False and not public["comparison"]["links"]
    assert _release_result(raw, plan.versions)["status"] == "partial"

    # For this counterexample the archived vote is just a fixture that admits both
    # single-paper claims. The new question has no live verifier receipt.
    comparison_plan = SimpleNamespace(**{**vars(plan),
        "question": "分别说明两篇论文各自的方法和局限，再比较两种方法的适用范围。"})
    control = ArchiveClient(generation, verification)
    control_raw, control_public = p_raw.run(index, comparison_plan, registry, count, control)
    assert len(control.calls) == 2 and control_raw["verification"]["status"] == "admitted"
    assert control_public["status"] == "partial" and control_public["reason"] == "comparison_evidence_incomplete"
    assert not control_public["comparison"]["links"]
    return {"previous": prior["published"]["status"], "now": public["status"],
            "verification_replayed": True, "citation_count": len(public["citations"]),
            "conditions_complete": all(row["ok"] for row in raw["verification"]["condition_checks"]),
            "comparison_without_links_control": control_public["status"]}


def main(acceptance, historical, c08_v0_run=None):
    os.environ["QRESEARCH_V510"] = "protocol"
    os.environ["QRESEARCH_VERIFICATION_PROTOCOL"] = "legacy"
    for name, digest in read(acceptance / "SHA256SUMS.json").items():
        verify(acceptance / name, digest)
    frozen_run = read(acceptance / "FREEZE.json")
    verify(historical / "FREEZE.json", frozen_run["historical_freeze_sha256"])
    freeze = read(historical / "FREEZE.json")
    snapshot = next(Path(name) for name in freeze["corpus_files_sha256"] if Path(name).name == "manifest.json")
    verify(snapshot, freeze["corpus_files_sha256"][str(snapshot)])
    index = EvidenceIndex(snapshot.parent)
    count = TokenCounter(DEFAULT_TOKENIZER)
    assert index.snapshot == freeze["snapshot_id"] and count.identity == freeze["tokenizer"]
    ledger = read(acceptance / "live/LEDGER.json")
    results = {}
    for key in frozen_run["schedule"]:
        verify(historical / f"{key}.json", frozen_run["frozen_cases_sha256"][key])
        frozen = read(historical / f"{key}.json")
        registry = frozen["arms"]["M2"]["registry"]
        case = frozen["case"]
        plan = SimpleNamespace(**asdict(plan_question(case["question"], versions=case["versions"])),
                               output_tokens=frozen_run["caps"]["generation"])
        original = read(acceptance / f"live/{key}.json")
        assert original["question"] == plan.question and original["versions"] == list(plan.versions)
        attempts = [row for row in ledger["attempts"] if row["cell"] == key]
        receipt_paths = [acceptance / f"live/requests/{row['id']:03}-{key}-{row['stage']}.response.json"
                         for row in attempts]
        receipts = [read(path) for path in receipt_paths]
        if key == "C08":
            verification = capture(index, plan, registry, count, receipts[0])
            assert {claim["paper_version"] for claim in verification["claims"]} == set(plan.versions)
            assert all(claim["source_condition"] for claim in verification["claims"])
            assert all(claim["source_condition"].lower() in " ".join(
                verification["evidence"][label]["text"].lower() for label in claim["evidence"])
                for claim in verification["claims"])
            # No archived verification response exists. Use a negative fixture to
            # check that even direct votes cannot bypass an absent condition.
            vote = {"coverage": "complete", "claims": [
                {"unit": claim["unit"], "support": "direct", "relation": "entailed", "condition": "not_applicable"}
                for claim in verification["claims"]]}
            fixture = {**receipts[0], "text": json.dumps(vote)}
            raw, published = p_raw.run(index, plan, registry, count, ArchiveClient(receipts[0], fixture))
            assert published["status"] == "refused" and "CONDITIONS_UNCONFIRMED" in published["verification_reasons"]
            assert all(check["state"] == "uncertain" for check in raw["verification"]["condition_checks"])
            results[key] = {"previous": original["published"]["reason"], "now": "reached_verification_boundary",
                            "generation_run_had_verification_receipt": False, "not_applicable_fixture_blocked": True}
            if c08_v0_run:
                results[key]["delivery_replay"] = replay_verified_c08(
                    c08_v0_run, frozen_run, receipt_paths[0], index, plan, registry, count, receipts[0])
            continue
        client = ArchiveClient(*receipts)
        raw, published = p_raw.run(index, plan, registry, count, client)
        detail = {"previous": original["published"]["reason"], "now": published["reason"],
                  "file_backed_calls": len(client.calls)}
        if key == "C02":
            assert published["reason"] == "source_object_mismatch" and len(client.calls) == 1
            assert raw["error"]["message"].startswith("Claim 4 "), raw
            components = raw["evidence_expansions"]["E112"]
            assert [(ref["char_start"], ref["char_end"]) for ref in components] == [(175, 302), (303, 419)]
            # Exercise the request boundary for the first three claims separately.
            # The complete saved candidate is still blocked as asserted above.
            draft = deepcopy(json.loads(receipts[0]["text"]))
            draft["claims"] = draft["claims"][:3]
            narrower = {**receipts[0], "text": json.dumps(draft, ensure_ascii=False)}
            bound = capture(index, plan, registry, count, narrower)["evidence"]["E112"]["text"]
            assert "over non-abelian groups." in bound and "the obtained families" in bound
            detail.update(expanded="E112", remaining_blocked_unit=4)
        elif key == "C06":
            assert len(client.calls) == 2 and published["status"] == "refused"
            assert published["verification_reasons"] == ["UNVERIFIED_MATH"], published
            span = next(item for item in raw["evidence_registry"] if item["citation_id"] == "E130")
            assert [(ref["char_start"], ref["char_end"]) for ref in span["sources"]] == [(3245, 3376)]
            assert "= 1 for any σ ∈V" in client.calls[1]["evidence"]["E130"]["text"]
            detail.update(span=[3245, 3376], verification_reasons=published["verification_reasons"])
        else:
            assert published["reason"] == "comparison_evidence_incomplete" and not client.calls
            assert published["missing_evidence_papers"] == list(plan.versions[1:])
        results[key] = detail
    print(json.dumps({"cases": results, "model_requests": 0}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acceptance", type=Path)
    parser.add_argument("historical_freeze_directory", type=Path)
    parser.add_argument("--c08-v0-run", type=Path)
    args = parser.parse_args()
    main(args.acceptance, args.historical_freeze_directory, args.c08_v0_run)
