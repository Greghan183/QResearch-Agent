"""Opt-in question constraints and conservative scientific screening."""

from dataclasses import dataclass
from functools import lru_cache
import os
import re
import unicodedata

from .query_rewrite import QueryRewriter

PROTOCOL = "question_contract_v1"
CLAIM_TYPES = ("direct_evidence", "mathematical_definition", "derivation", "experimental_result", "interpretation")
COVERAGE = ("complete", "partial", "entity_substitution", "comparison_mismatch",
            "background_only", "missing_conditions", "uncertain")

GENERATE = (
    "按题意先回答核心关系，再给背景。保留明确对象、比较两侧及适用条件。只写可核验部分。"
    "claim_type 区分论文事实、数学定义、推导、实验值和解释。推导需给出 premises、steps 和 conclusion。"
)
VERIFY = (
    "另判 question_coverage：按原题与题意约束，核对被支持的论断是否回答所指定对象、关系、输出和条件。"
    "近义表述可接受，不能仅作关键词匹配。对象替换用 entity_substitution，比较对象错用 comparison_mismatch，"
    "仅背景用 background_only，缺必要条件用 missing_conditions，无法判断用 uncertain。"
    "核对半正定/正定、严格性、整数与取整、等式与界、自由及求和下标、算符作用空间、独立性和统计判据。"
    "检查实验范围、时间限定和每个所问参数的含义。只用已绑定原文核验，不将推导或解释当文献原话。"
)
SETTINGS = {
    "logical_error_rate": "请补充实验的噪声或错误数据、纠错线路、运行轮数及解码器。",
    "paper_identity": "请提供论文标题、DOI、arXiv 版本或链接；若仍要判断何为最新，请注明时间范围。",
    "confidence": "请补充接受判据、采样独立性或其他抽样假设，以及备择假设下的通过概率或其上界。",
    "experimental_comparison": "请补充可比较的噪声设置、码参数、解码器、评价指标及资源预算。",
}


def clean(text):
    return unicodedata.normalize("NFKC", text).casefold()


PHYSICAL = re.compile(r"物理.{0,8}(?:pauli|泡利|算符)|physical.{0,12}(?:pauli|operators?)")
LOGICAL = re.compile(r"逻辑.{0,8}(?:pauli|泡利|算符|[xyz])|logical.{0,8}(?:pauli|[xyz])|\b[xyz]_?l\b")
BARE_PAULIS = re.compile(r"(?:pauli|泡利)\s*\$?[xyz]\$?\s*(?:和|与|、|及|and|,)\s*\$?[xyz]\b")
PROJECTION = re.compile(r"直接.{0,9}投影|direct\s+(?:projective\s+measurement|projection)")
LOCAL_TEST = re.compile(r"随机.{0,12}(?:局域|局部).{0,9}(?:验证|测量)|random\w*.{0,24}local.{0,18}(?:verif|measure|test)")
SUPEROPERATOR = re.compile(r"算符空间|超算符|operator space|superoperator")
HILBERT = re.compile(r"希尔伯特空间|hilbert space")
PSD = re.compile(r"半正定|\bpositive[- ]semi[- ]?definite\b|(?<![<>])(?:≥|>=)\s*0")
PD = re.compile(r"(?<!半)正定|\bpositive definite\b")
ROUNDING = re.compile(r"floor|ceil|取整|⌊|⌈|\\lfloor|\\lceil")
ODD = re.compile(r"奇数|\bodd\b")
BOUND = re.compile(r"至多|不超过|上界|at most|upper bound|no greater than|≤|<=")
BEFORE = re.compile(r"测量前|before\s+(?:(?:the|local|performing|any|pauli|projective)\s+){0,5}measurements?|pre[- ]measurement")
THROUGHOUT = re.compile(r"(?:整个|全程|过程中).{0,18}(?:测量|通信)|测量过程.{0,22}通信|(?:throughout|during).{0,22}measurement")
COMMUNICATION = re.compile(r"通信|communication")
OPERATOR_SUPPORT = re.compile(r"(?:子空间|subspace).{0,16}(?:支持|支撑)|(?:支持|支撑|support).{0,21}(?:子空间|subspace)")
MATRIX_DIMENSION = re.compile(r"matrix|matrices|矩阵")
DEFINED = re.compile(r"代表|表示|定义为|denot\w+|represent\w*|stands? for|number of|code distance|码距|码的距离")


@dataclass(frozen=True)
class QuestionContract:
    original_question: str
    task_type: str
    target_entities: tuple[str, ...]
    requested_relations: tuple[str, ...]
    explicit_conditions: tuple[str, ...]
    requested_output: str
    uncertainty_requirements: tuple[str, ...]
    terminology: str = ""

    def prompt_fields(self):
        return {key: value for key, value in vars(self).items() if value and key != "original_question"}


@lru_cache(maxsize=1)
def terminology():
    return QueryRewriter()


def build_contract(question, task_type="research_qa"):
    q = clean(question)
    entities, relations, conditions, missing = [], [], [], []
    if PHYSICAL.search(q) or (BARE_PAULIS.search(q) and not LOGICAL.search(q)):
        entities.append("物理 Pauli 算符")
    if LOGICAL.search(q):
        entities.append("逻辑算符")
    if SUPEROPERATOR.search(q):
        entities.append("算符空间")
    elif HILBERT.search(q) or OPERATOR_SUPPORT.search(q):
        entities.append("Hilbert 空间及题设子空间")
    if PROJECTION.search(q) and LOCAL_TEST.search(q):
        entities.extend(("直接投影测量", "随机局域验证测量"))
    else:
        pair = re.search(r"(?:比较\s*)?([^，。？！?]{2,38}?)[与和]([^，。？！?]{2,38}?)(?:的)?(?:主要)?(?:区别|差异|异同)", question)
        if pair:
            entities.extend(part.strip(" 的") for part in pair.groups())
    for pattern, relation in (
        (r"对易|commut", "对易关系"),
        (r"比较|区别|差异|compare|difference|versus", "比较"),
        (r"多少|概率|数值|置信度|probability|how many", "量或数值"),
        (r"代表什么|参数.*含义|what do .*mean", "参数定义"),
    ):
        if re.search(pattern, q):
            relations.append(relation)
    for pattern in (
        r"(?:满足|假设|给定|assuming|provided that)\s*[^，。？?,;；]{1,92}",
        r"独立同分布|\bi\.?i\.?d\.?\b|independent and identically distributed",
        r"(?:奇数|偶数|整数)\b|\b(?:odd|even|integer)\b",
    ):
        conditions.extend(match.group() for match in re.finditer(pattern, question, re.I))
    output = next((label for pattern, label in (
        (r"推导|证明|derive|prove", "推导或证明"),
        (r"投影算符形式|projector form", "投影算符形式"),
        (r"写出|给出公式|write down", "明确关系或公式"),
        (r"什么是|定义|what is", "定义"),
    ) if re.search(pattern, q)), "")
    limited = re.search(r"只知道|仅知|仅据|只根据|only know|solely|by itself", q)
    if limited and re.search(r"逻辑错误率|logical error rate", q):
        missing.append("logical_error_rate")
    if re.search(r"没有提供|未给出|without|unspecified", q) and re.search(r"标题|作者|链接|title|doi", q):
        if re.search(r"论文|paper|article", q):
            missing.append("paper_identity")
    if limited and re.search(r"置信|confidence", q) and re.search(r"测量|采样|measurements?|samples?", q):
        missing.append("confidence")
    if re.search(r"不知道|未知|未给出|unspecified|unknown|without", q) and re.search(
        r"优于|更好|better|superior", q
    ) and re.search(r"噪声|解码器|noise|decoder", q):
        missing.append("experimental_comparison")
    expansions = terminology().queries(question, maximum=1)
    terms = expansions[1].removeprefix(question + "\n") if len(expansions) > 1 else ""
    return QuestionContract(question, task_type, tuple(entities), tuple(relations),
                            tuple(dict.fromkeys(conditions)), output or ("比较" if "比较" in relations else ""),
                            tuple(missing), terms)


def active_contract(question, version=None):
    protocol = os.getenv("QRESEARCH_VERIFICATION_PROTOCOL", "legacy")
    if protocol == "legacy":
        return None
    if protocol != PROTOCOL:
        raise ValueError(f"Unknown verification protocol: {protocol}")
    return build_contract(question, "paper_qa" if version else "research_qa")


def from_assembly(assembled):
    protocol = assembled.get("verification_protocol")
    if protocol is None:
        return None
    if protocol != PROTOCOL or assembled.get("question_contract_task") not in {"research_qa", "paper_qa"}:
        raise ValueError("Unrecognized verification protocol on assembled evidence")
    return build_contract(assembled["question"], assembled["question_contract_task"])


def coverage_issue(contract, claims, vote):
    texts = [clean(claim["text"]) for claim in claims]
    if contract.target_entities and texts:
        text = " ".join(texts)
        if ("物理 Pauli 算符" in contract.target_entities and "逻辑算符" not in contract.target_entities
                and LOGICAL.search(text) and not (PHYSICAL.search(text) or BARE_PAULIS.search(text)
                                                 or re.search(r"\b(?:xz|zx|[xz]\s*[xz])\s*=", text))):
            return "QUESTION_ENTITY_SUBSTITUTION"
        if ("直接投影测量" in contract.target_entities and not (PROJECTION.search(text) or LOCAL_TEST.search(text))
                and re.search(r"\b[a-z]{2,6}\b.{0,38}(?:而|相比|whereas|while|versus)\s*\b[a-z]{2,6}\b", text)):
            return "QUESTION_COMPARISON_MISMATCH"
    if vote in COVERAGE and vote not in {"complete", "partial"}:
        return "QUESTION_" + vote.upper()
    return None


def claim_issues(contract, claim, evidence):
    q, text, sources = map(clean, (contract.original_question, claim["text"], evidence))
    issues = []
    ordinary_density_positivity = (
        re.search(r"密度矩阵|density (?:matrix|operator)", text)
        and re.search(r"\bpositive\s+(?:operator|with|and)|density.{0,55}\bpositive\b", sources)
    )
    if (PD.search(text) and not PD.search(sources) and (PSD.search(sources) or ordinary_density_positivity)
            and not re.search(r"并非正定|不必(?:是)?正定|不要求正定|not (?:necessarily )?positive definite", text)):
        issues.append("MATH_POSITIVITY_STRENGTHENED")
    symbolic = re.sub(r"\s|\\left|\\right|\$", "", text).replace("−", "-")
    if (re.search(r"\((?:[a-z])-1\)/2|\\(?:d?frac)\{[a-z]-1\}\{2\}", symbolic)
            and re.search(r"(?:码距|距离|distance).{0,26}(?:纠正|correct)|保证可纠正", text)
            and not (ROUNDING.search(text) or ODD.search(q + " " + text))):
        issues.append("MATH_INTEGER_ROUNDING_UNCONFIRMED")
    strict = re.search(r"\b([a-zα-ω])\s*([<>])\s*(-?\d+(?:\.\d+)?)\b", text)
    if strict:
        variable, sign, value = map(re.escape, strict.groups())
        weak = "(?:≤|<=)" if sign == "<" else "(?:≥|>=)"
        if re.search(rf"\b{variable}\s*{weak}\s*{value}\b", sources):
            issues.append("MATH_STRICT_INEQUALITY_UNCONFIRMED")
    equality = re.search(r"\b([a-zα-ω])\s*=\s*(-?\d+(?:\.\d+)?)\b", text)
    if equality and not BOUND.search(text):
        variable, value = map(re.escape, equality.groups())
        bound = rf"\b{variable}\s*(?:≤|<=|is at most |不超过)\s*{value}\b"
        if re.search(bound, sources) and not re.search(rf"\b{variable}\s*=\s*{value}\b", sources):
            issues.append("MATH_BOUND_ASSERTED_AS_EQUALITY")
    matrix = re.search(r"[⟨〈][˜̃~]?([a-z])\|[^⟩〉\n]+\|[˜̃~]?\1[⟩〉]\s*=\s*[^，。;]{0,24}δ_?\{?([a-z])([a-z])", symbolic)
    if matrix and matrix[2] != matrix[3]:
        issues.append("MATH_MATRIX_ELEMENT_FREE_INDEX")
    if (OPERATOR_SUPPORT.search(q) and re.search(r"投影算符|projector", q)
            and SUPEROPERATOR.search(text) and not HILBERT.search(text)):
        issues.append("MATH_OPERATOR_SPACE_MISMATCH")
    if (re.search(r"(?:完全支持|fully supported).{0,36}(?:子空间|subspace)", text)
            and re.search(r"\btr\s*\([^)]*\)\s*=\s*dim\b", text)):
        issues.append("MATH_SUPPORT_TRACE_DIMENSION")
    if (COMMUNICATION.search(text) and COMMUNICATION.search(sources) and BEFORE.search(sources)
            and THROUGHOUT.search(text) and not (BEFORE.search(text) or THROUGHOUT.search(sources))):
        issues.append("SCIENTIFIC_TEMPORAL_SCOPE_EXPANSION")
    if ("参数定义" in contract.requested_relations and DEFINED.search(text) and MATRIX_DIMENSION.search(sources)
            and re.search(r"\bmatrix\s+of size\b|\bmatrices\s+of size\b|\bis represented by (?:\w+ ){0,4}matrices\b|矩阵.{0,12}(?:大小|维数)", sources)
            and not DEFINED.search(re.sub(r'\bis represented by\b', '', sources))):
        issues.append("PARAMETER_DEFINITION_NOT_IN_BOUND_EVIDENCE")
    assumes_iid = re.search(r"假设.{0,18}独立同分布|(?:assume|require)\w*.{0,25}(?:i\.?i\.?d\.?|independent and identically distributed)", text)
    source_allows_non_iid = re.search(r"不要求.{0,12}独立同分布|(?:non[- ]i\.?i\.?d\.?|without.{0,14}i\.?i\.?d\.?)", sources)
    if assumes_iid and source_allows_non_iid and not re.search(r"不(?:要求|假设)|does not|need not", text):
        issues.append("SCIENTIFIC_IID_ASSUMPTION_CONFLICT")
    if claim.get("claim_type") == "derivation":
        issues.append("DERIVATION_REVIEW_REQUIRED")
    return issues


def refusal_explanation(contract, result):
    error = result.get("error", {})
    reason = result.get("reason")
    if reason == "context_budget_error" or error.get("category") == "context_budget_error":
        return "本轮超出模型上下文预算，未完成回答或核验。可缩小问题范围后再试。"
    if reason == "request_budget_exhausted" or error.get("category") == "request_budget_exhausted":
        return "本轮模型请求额度已用完，未完成生成或核验。"
    if error:
        return "本轮处理发生技术异常，未完成生成或核验。请查看运行记录中的错误阶段和原因。"
    if contract.uncertainty_requirements:
        return "根据题目已给的信息，本轮无法确认所问的具体结果。" + " ".join(
            SETTINGS[key] for key in contract.uncertainty_requirements
        )
    if reason == "no_admissible_evidence":
        return "本轮未检索到可准入的正文证据。可补充相关论文版本或原文章节。"
    if reason in {"insufficient_answer_coverage", "question_contract_review_required"}:
        return "本轮可核验内容未回答原题的对象、关系或必要条件。可明确所指对象、比较范围或已有假设。"
    scientific = set(result.get("verification", {}).get("reasons", ()))
    if reason == "scientific_conditions_review_required" or scientific & {"UNVERIFIED_MATH", "CONDITIONS_UNCONFIRMED"}:
        return "候选论断的数学条件、引用支持或推导尚有待复核之处。具体论断和原因见核验详情。"
    return "已有原文未能支持足够的候选论断。可提供更具体的论文、原文章节或适用条件。"


def describe_refusal(result, contract):
    if contract and result.get("status") in {"refused", "error"}:
        result["refusal_explanation"] = refusal_explanation(contract, result)
    if contract and result.get("status") in {"answer", "partial"} and contract.uncertainty_requirements:
        result["question_followup"] = " ".join(SETTINGS[key] for key in contract.uncertainty_requirements)
    return result
