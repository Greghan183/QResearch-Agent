"""Short-lived, per-browser research context. No history becomes evidence."""

import re
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

SINGLE_REFERENCE = re.compile(r"这篇(?:论文|文章|研究)|该(?:篇)?论文|该研究|它(?:的|采用|使用|提出|如何|是)|上述(?:实验|论文|研究)")
PAIR_REFERENCE = re.compile(r"(?:这|上述|前述|刚才的)两(?:篇论文|种方法)|它们的(?:方法|区别)|"
                            r"^\s*(?:请(?:说明|比较)\s*)?两种方法(?:的区别|有何区别|有什么区别)")


def reference_kind(question):
    single, pair = bool(SINGLE_REFERENCE.search(question)), bool(PAIR_REFERENCE.search(question))
    return "ambiguous" if single and pair else "pair" if pair else "single" if single else None


class ResearchTurn(BaseModel):
    question: str
    task: str
    tool: str
    status: str
    receipt: str | None
    evidence_ids: tuple[str, ...]
    citations: tuple[str, ...]
    result: dict


class ResearchSession(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    revision: int = 0
    paper: str | None = None
    comparison_papers: tuple[str, ...] = ()
    topic: str = ""
    last_task: str | None = None
    turns: list[ResearchTurn] = Field(default_factory=list, max_length=3)

    @property
    def token(self):
        return f"{self.id}:{self.revision}"

    def general_history(self):
        """Use only consecutive, displayed basic answers as conversation context."""
        history = []
        for turn in reversed(self.turns):
            if turn.task != "general_knowledge" or turn.status != "answered":
                break
            history.append({"question": turn.question, "answer": turn.result["knowledge"]["text"]})
        return history[::-1]

    def resolve(self, question, explicit):
        if explicit:
            return tuple(explicit), "explicit"
        kind = reference_kind(question)
        if kind is None:
            return (), "none"
        if kind == "single" and self.paper and not self.comparison_papers:
            return (self.paper,), "session"
        if kind == "pair" and len(self.comparison_papers) == 2 and not self.paper:
            return self.comparison_papers, "session"
        if kind == "pair":
            raise ValueError("比较对象不明确，请提供两篇论文的精确 arXiv 版本。")
        raise ValueError("论文指代不明确，请提供你要追问的精确 arXiv 版本。")

    def record(self, question, result):
        answer = result.get("answer") or {}
        knowledge = result.get("knowledge", {})
        output = result.get("tool_output", {})
        inputs = result.get("inputs", {})
        task = result.get("route_task", result["task"])
        if task == "ask":
            task = "ask_paper" if inputs.get("paper") else "ask_corpus"
        if "tool_output" in result:
            if task in {"ask", "ask_corpus", "ask_paper", "explore", "analyze", "compare", "inspect_source"}:
                paper = output.get("version_id") if task == "inspect_source" else inputs.get("paper")
                pair = tuple(inputs.get("papers", ()))
                if (paper, pair) != (self.paper, self.comparison_papers) or not self.topic:
                    self.topic = question[:400]
                self.paper, self.comparison_papers = paper, pair
        self.last_task = task
        self.revision += 1
        evidence = (source["evidence_id"] for entry in output.get("registry", ()) for source in entry["sources"])
        receipt = result.get("artifact")
        turn = ResearchTurn(question=question, task=task, tool=result["tool"],
                            status=answer.get("status") or knowledge.get("status")
                            or ("error" if result.get("error") else output.get("status", "executed")),
                            receipt=str(Path(receipt)) if receipt else None, evidence_ids=tuple(dict.fromkeys(evidence)),
                            citations=tuple(item["citation_id"] for item in answer.get("citations", ())), result=result)
        self.turns = [*self.turns[-2:], turn]
        return turn
