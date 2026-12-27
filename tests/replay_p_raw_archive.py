"""File-only regression of the four frozen P-Raw cases (local audit ZIP required)."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qa_generation.evidence_context import EvidenceIndex
from scientific_rag import p_raw
from scientific_rag.chunks import TokenCounter
from scientific_rag.question_planner import plan_question
from scientific_rag.research_agent import DEFAULT_TOKENIZER


class ArchiveClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def structured(self, messages, schema, **options):
        self.calls.append(json.loads(messages[1]["content"]))
        assert self.responses, "Unexpected inference attempt"
        return self.responses.pop(0)


def main(path):
    os.environ["QRESEARCH_V510"] = "protocol"
    os.environ["QRESEARCH_VERIFICATION_PROTOCOL"] = "legacy"
    with ZipFile(path) as archive:
        checksums = json.loads(archive.read("SHA256SUMS.json"))["files"]

        def read(name):
            content = archive.read(name)
            assert sha256(content).hexdigest() == checksums[name], name
            return json.loads(content)

        freeze = read("frozen/FREEZE.json")
        ledger = read("live/LEDGER.json")
        snapshot_file = next(Path(name) for name in freeze["corpus_files_sha256"] if Path(name).name == "manifest.json")
        assert sha256(snapshot_file.read_bytes()).hexdigest() == freeze["corpus_files_sha256"][str(snapshot_file)]
        index = EvidenceIndex(snapshot_file.parent)
        count = TokenCounter(DEFAULT_TOKENIZER)
        assert index.snapshot == freeze["snapshot_id"] and count.identity == freeze["tokenizer"]
        outcomes = {}
        for case in ("C02", "C06", "C08", "C09"):
            frozen = read(f"frozen/{case}.json")
            original = read(f"live/{case}-M2.json")
            registry = frozen["arms"]["M2"]["registry"]
            question = frozen["case"]
            plan = SimpleNamespace(**asdict(plan_question(question["question"], versions=question["versions"])),
                                   output_tokens=freeze["settings"]["output"])
            attempts = [row for row in ledger["attempts"] if row["cell"] == f"{case}-M2"]
            replies = [read(f"live/requests/{row['id']:03}-{row['cell']}-{row['stage']}.response.json")
                       for row in attempts]
            archived = json.loads(replies[0]["text"])
            _, sentences = p_raw.sentence_registry(index, registry)

            def label(slot, phrase):
                span_ids = {source["span_id"] for entry in registry if entry["citation_id"] == slot
                            for source in entry["sources"]}
                matches = [label for label, entry in sentences.items()
                           if entry["sources"][0]["span_id"] in span_ids and phrase in entry["text"]]
                assert len(matches) == 1, (case, slot, phrase, matches)
                return matches[0]

            # The historical draft has Chunk IDs. Supply sentence-level IDs as
            # test annotations; preserve its claim, condition, side and link text.
            adapted = deepcopy(archived)
            if case == "C02":
                nonabelian = label("E01", "linear minimum distance a non-abelian group")
                cyclic = label("E01", "the cyclic group of size")
                for unit, claim in enumerate(adapted["claims"], 1):
                    claim["evidence"] = [cyclic if unit == 4 else nonabelian]
            elif case == "C06":
                exact = label("E02", "for any σ ∈V")
                adapted["claims"][0]["evidence"] = [exact]
            elif case == "C08":
                lp = label("E01", "adding redundant parity checks")
                for claim in adapted["claims"]:
                    claim["evidence"] = [lp]
            if case != "C09":
                replies[0] = {**replies[0], "text": json.dumps(adapted, ensure_ascii=False)}
            client = ArchiveClient(*replies)
            raw, published = p_raw.run(index, plan, registry, count, client)
            expected = {"C02": ("source_object_mismatch", 1), "C06": ("citation_verification_failed", 2),
                        "C08": ("missing_candidate_paper_coverage", 1), "C09": ("comparison_evidence_incomplete", 0)}
            assert (published["reason"], len(client.calls)) == expected[case], (case, published)
            assert published["status"] in {"refused", "error"} and not published["citations"]
            if case == "C02":
                assert raw["error"]["message"].startswith("Claim 4 ")
            elif case == "C06":
                assert published["verification_reasons"] == ["UNVERIFIED_MATH"]
                assert set(client.calls[1]["evidence"]) == {exact}
                assert len(raw["evidence_registry"][0]["sources"]) == 1
                assert client.calls[1]["evidence"][exact]["text"] == sentences[exact]["text"]
                assert raw["verification"]["supported_units"] == 1
            elif case in {"C08", "C09"}:
                assert published["missing_evidence_papers"] == question["versions"][1:]
            outcomes[case] = {"archived": original["published"]["reason"], "replay": published["reason"],
                              "file_backed_calls": len(client.calls)}
        print(json.dumps({"cases": outcomes, "model_requests": 0}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    main(parser.parse_args().archive)
