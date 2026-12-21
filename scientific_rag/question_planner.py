"""Build an experiment plan from the user question and existing routing output."""
from dataclasses import dataclass
import re

from .question_contract import build_contract
from .router import explicit_papers

OUTPUT_TOKENS = {
    "concept": 384, "paper_fact": 512, "algorithm": 640, "mathematics": 768, "comparison": 1024,
}
DIMENSION_PATTERNS = {
    "research_question": r"目标|目的|问题|objective|aim",
    "method": r"方法|算法|步骤|协议|机制|原理|algorithm|method|protocol",
    "assumptions": r"假设|条件|前提|assumption|hypothes|provided",
    "noise_model": r"噪声|误差模型|noise model|depolariz|erasures?",
    "setup": r"实验|仿真|模拟|测量|资源|设置|experiment|simulation|measurement|setup",
    "results": r"结果|性能|量纲|指标|概率|阈值|数值|上界|result|metric|threshold",
    "limitations": r"范围|局限|限制|边界|limitation|scope|applicability",
}


@dataclass(frozen=True)
class QuestionPlan:
    question: str
    category: str
    versions: tuple[str, ...]
    entities: tuple[str, ...]
    subquestions: tuple[str, ...]
    conditions: tuple[str, ...]
    dimensions: tuple[str, ...]

    @property
    def output_tokens(self):
        return OUTPUT_TOKENS[self.category]


def plan_question(question, *, versions=()):
    question = question.strip()
    if not question:
        raise ValueError("Question is required")
    named = tuple(dict.fromkeys(explicit_papers(question)))
    scopes = tuple(versions) or named
    if (len(scopes) > 2 or len(scopes) != len(set(scopes)) or
            any(not re.fullmatch(r"(?:[a-z-]+/\d{7}|\d{4}\.\d{4,5})v[1-9]\d*", v) for v in scopes)):
        raise ValueError("Choose up to two distinct exact arXiv versions")
    if named and set(named) != set(scopes):
        raise ValueError("Question and resolved paper scopes disagree")
    q = question.casefold()
    if len(scopes) == 2:
        category = "comparison"
    elif re.search(r"公式|推导|证明|定理|算符形式|formula|derive|proof|theorem", q):
        category = "mathematics"
    elif re.search(r"算法|机制|步骤|如何实现|algorithm|mechanism|procedure", q):
        category = "algorithm"
    elif scopes or re.search(r"论文|作者|实验|paper|authors|experiment", q):
        category = "paper_fact"
    else:
        category = "concept"
    contract = build_contract(question, "paper_qa" if scopes else "research_qa")
    dimensions = tuple(key for key, pattern in DIMENSION_PATTERNS.items() if re.search(pattern, q))
    if len(scopes) == 2 and not dimensions:
        dimensions = ("method", "assumptions", "results")
    clauses = tuple(part.strip() for part in re.split(r"[。？！?；;]|\n", question) if part.strip())
    conditions = tuple(dict.fromkeys((*contract.explicit_conditions,
        *(part for part in clauses if re.search(r"仅当|只有|在.{1,35}(?:下|时)|under\s|when\s|assuming", part, re.I)))))
    return QuestionPlan(question, category, scopes, contract.target_entities, clauses or (question,),
                        conditions, dimensions)
