"""Portable regressions for the opt-in V0.6.1 QA checks."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from qa_generation import quality

path = Path(__file__).resolve().parents[1] / "experiments/v061-third-pilot/production_revision.py"
spec = spec_from_file_location("production_revision_test_module", path)
revision = module_from_spec(spec)
spec.loader.exec_module(revision)

def candidate(question, answer, source):
    draft = revision.generate_draft({"question": question, "answer": answer}, source)
    return revision.validate(draft, [source], [])

def evidence(text):
    return {"kind": "research_method", "text": text, "target_text": text,
            "version_id": "2601.01234v1", "review_status": "unreviewed"}

def test_short_technical_answer_is_a_language_exception_only():
    for answer in ("Hadamard test", "Sampler", "JSON"):
        source = evidence(f"The quantum circuit workflow uses {answer} as its primary method.")
        question = "在 arXiv:2601.01234v1 的量子电路流程中，采用的主要方法是什么？"
        draft = revision.generate_draft({"question": question, "answer": answer}, source)
        assert "chinese_or_length" in quality.validate(draft, [source], [])
        assert revision.validate(draft, [source], []) == []
        assert "chinese_or_length" in candidate(question, "Unsupported", source)

def test_study_scope_and_object_are_checked():
    source = evidence("The measurements in the Clifford circuit satisfy nontrivial correlations.")
    assert "source_object_label_mismatch" in candidate(
        "在 arXiv:2601.01234v1 的经典线性码研究中，测量有何性质？", "测量满足非平凡关联。", source)
    assert "missing_study_identifier" in candidate(
        "该论文里的测量有何性质？", "测量满足非平凡关联。", source)

def test_number_and_math_gates_remain():
    source = evidence("The researchers use a decoder to verify the Clifford circuit.")
    flags = candidate("在 arXiv:2601.01234v1 中，如何验证量子电路？", "公式为 17。", source)
    assert {"unverified_math", "claim_numeric_or_unit", "answer_numeric_or_unit"} <= set(flags)
