"""Streamlit entry point for the QResearch-Agent workspace."""

import atexit
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st

from scientific_rag.router import AnswerMode, TaskType
from scientific_rag.session import ResearchSession
from web_demo.backend import COLLECTION, SNAPSHOT, QueryError, ollama_status, open_workspace

CSS = Path(__file__).with_name("styles.css")
STATUS_TEXT = {
    "question_contract_review_required": "题意覆盖需要复核",
    "scientific_conditions_review_required": "科学条件或引用支持需要复核",
    "insufficient_answer_coverage": "论断没有覆盖所问内容",
    "citation_verification_failed": "引文未能支持候选论断",
    "insufficient_evidence_candidate": "现有证据不足以形成可核验论断",
    "scientific_scope_review_required": "论文归属或科学论断需要复核",
    "no_admissible_evidence": "没有可用的原文证据",
    "model_runtime_error": "本地模型请求失败，请检查 Ollama 和模型状态",
    "structured_output_error": "模型输出不符合核验流程要求的结构",
    "invalid_candidate_claim": "模型草稿的论断或引用格式不符合要求，尚未进入科学核验",
    "subset_verification_failed": "候选子集未通过重新核验",
    "subset_evidence_changed": "子集证据与原始证据清单不一致",
    "subset_receipt_mismatch": "子集核验回执与原请求不匹配",
    "subset_response_invalid": "子集核验回执格式无效",
    "comparison_link_verification_failed": "共同点或差异未通过双来源核验",
    "invalid_comparison_link": "共同点或差异未按论文和维度正确配对",
    "comparison_condition_not_in_claim": "列出的条件未包含在拟核验论断中",
    "comparison_verifier_coverage_error": "核验回执漏报或重复报告比较配对",
}
ISSUE_TEXT = {
    "MIXED_OR_WRONG_PAPER_SCOPE": "同一论断混用论文版本或引用超出指定范围",
    "EXPLICIT_PAPER_ID_CONFLICT": "论断声明的论文版本与引文冲突",
    "NAMED_PAPER_CITATION_CONFLICT": "论文题名与引文归属冲突",
    "TRANSLATION_EQUIVARIANCE_MISMATCH": "论断混淆平移不变性与平移等变性",
    "ERROR_SUBJECT_POLARITY_CONFLICT": "论断与证据中的错误条件冲突",
    "FRACTIONAL_INTEGER_CONDITION_CONFLICT": "论断把整数结论扩展到了分数解",
    "SIMULATION_HARDWARE_CONFLICT": "论断混淆模拟与真机实验",
    "CROSS_PAPER_RANKING_WITHOUT_COMMON_BASIS": "跨论文排序缺少共同依据",
    "CONDITIONS_UNCONFIRMED": "科学条件未获确认",
    "CLAIM_UNSUPPORTED": "引文未支持论断",
    "CLAIM_UNCERTAIN": "引文支持不确定",
    "RELATION_MISSING": "引文缺少论断所述关系",
    "RELATION_CONFLICT": "论断所述关系与证据冲突",
    "RELATION_UNCERTAIN": "论断所述关系无法确认",
    "DECLARED_PAPER_CITATION_CONFLICT": "论断标注的论文版本与实际证据归属冲突",
    "CROSS_PAPER_CLAIM_REQUIRES_LINK": "跨论文结论须绑定两侧各自的论断和证据",
}
DIMENSION_LABELS = {"research_question": "研究问题", "method": "核心方法", "assumptions": "假设与必要条件",
                    "noise_model": "噪声模型", "setup": "实验设置", "results": "关键结果", "limitations": "局限"}
BASIS_LABELS = {"noise_model": "噪声模型", "setup": "实验设置", "metric": "性能指标"}
BASIS_STATES = {"matched": "一致", "different": "不同", "unknown": "证据不足"}
TASK_LABELS = {TaskType.FIND: "文献查找", TaskType.ASK_CORPUS: "全库科研问答", TaskType.ASK_PAPER: "指定论文问答",
               TaskType.EXPLORE: "科研探索",
               TaskType.ANALYZE: "单论文分析", TaskType.COMPARE: "双论文比较", TaskType.INSPECT_SOURCE: "原文定位",
               TaskType.SEARCH_QA: "Gold QA 查询", TaskType.GENERAL_KNOWLEDGE: "基础知识"}
ANSWER_MODES = {AnswerMode.AUTO: "自动回答", AnswerMode.GENERAL: "基础知识", AnswerMode.LITERATURE: "文献研究"}
GENERAL_NOTICE = "模型基础知识回答，未经文献核验。"
VERIFICATION_LABELS = {"unverified": "尚未核验", "model_verified": "已通过自动核验"}
EXAMPLE_QUESTIONS = (
    ("理解概念", "什么是量子纠错中的综合征？"),
    ("解读单篇论文", "arXiv:2604.27824v1 使用了什么实验硬件？"),
    ("核对原文", "请定位 arXiv:2604.27824v1 的 PDF 第 4 页。"),
)


@st.cache_resource(show_spinner=False)
def workspace_resource():
    context = open_workspace()
    workspace = context.__enter__()
    atexit.register(context.__exit__, None, None, None)
    return workspace


@st.cache_data(ttl=15, show_spinner=False)
def model_status():
    return ollama_status()


def markup(value):
    return escape(str(value))


def source_link(url, label):
    parsed = urlsplit(url or "")
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return markup(label)
    return f'<a href="{markup(url)}" target="_blank" rel="noopener noreferrer">{markup(label)}</a>'


def note(text, *, error=False):
    style = "qr-note qr-error" if error else "qr-note"
    role = "alert" if error else "status"
    st.html(f'<p class="{style}" role="{role}">{markup(text)}</p>')


def page_header(title, description=None, *, welcome=False):
    style = "qr-page-head qr-welcome" if welcome else "qr-page-head"
    lead = f"<p>{markup(description)}</p>" if description else ""
    st.html(f'<header class="{style}"><h1>{markup(title)}</h1>{lead}</header>')


def corpus_metrics(stats):
    labels = (("papers", "全文论文"), ("chunks", "检索片段"), ("gold", "已验收问答"))
    metrics = "".join(f'<div><dt>{label}</dt><dd>{format(stats[key], ",")}</dd></div>'
                      for key, label in labels)
    st.html(f'<dl class="qr-metrics" aria-label="知识库统计">{metrics}</dl>')


def sidebar(workspace, load_error):
    model, llm_status = model_status()
    embedding, embed_status = (workspace.embedding_status() if workspace else
                               ("BAAI/bge-m3", "随知识库初始化 · 当前未就绪"))
    corpus_status = "已连接 · 快照与索引已校验" if workspace else "知识库未就绪"
    with st.sidebar:
        st.html('<div class="qr-brand"><span aria-hidden="true">Q</span><div>QResearch-Agent</div></div>')
        with st.container(key="qr_new_chat"):
            st.button("＋ 新建对话", on_click=clear_research_session, width="stretch")
        page = st.radio("工作区", ("科研对话", "论文检索", "论文比较"), key="qr_navigation")
        if page == "科研对话":
            st.selectbox("回答模式", tuple(ANSWER_MODES), format_func=ANSWER_MODES.__getitem__, key="answer_mode")
            if st.session_state["answer_mode"] == AnswerMode.LITERATURE:
                st.checkbox("仅检索原文", key="chat_retrieve_only")
        state = "ready" if workspace else "offline"
        st.html(f'<p class="qr-connection qr-{state}">{corpus_status}</p>')
        with st.expander("运行环境", expanded=not workspace):
            st.html(f'''<dl class="qr-sidebar">
              <div><dt>知识库索引</dt><dd class="qr-machine">{COLLECTION}</dd>
                <dd><details><summary>快照 ID</summary><span class="qr-machine">{SNAPSHOT}</span></details></dd></div>
              <div><dt>语言模型</dt><dd>{markup(model)}</dd><dd class="qr-state">{markup(llm_status)}</dd></div>
              <div><dt>向量模型</dt><dd>{markup(embedding)}</dd><dd class="qr-state">{markup(embed_status)}</dd></div>
            </dl>''')
            if load_error:
                note(load_error, error=True)
    return page


def sources_html(sources):
    output = []
    for source in sources:
        authors = ", ".join(source["authors"])
        location = (f'arXiv:{source["version_id"]} · PDF 第 {source["page_number"]} 页 · '
                    f'字符 [{source["char_start"]}, {source["char_end"]})')
        license_link = source_link(source["license_url"], source["license"]) if source["display_allowed"] else ""
        output.append(f'''<div class="qr-source"><b>{markup(source["title"])}</b>
            <span>{markup(location)}</span><span>{markup(authors)}</span>
            <span>{source_link(source["url"], "打开原论文 PDF")} {license_link}</span>
            {"<span>摘录经索引规范化</span>" if license_link else ""}</div>''')
    return "".join(output)


def registry_html(entries, *, show_locations=False):
    pieces = []
    for entry in entries:
        source = entry["sources"][0]
        pages = "、".join(map(str, dict.fromkeys(item["page_number"] for item in entry["sources"])))
        summary = f"PDF 第 {pages} 页" if show_locations else source["title"]
        if (entry.get("section") or "").strip().casefold() in {"abstract", "摘要"}:
            summary += " · PDF 摘要"
        marker = ' <span class="qr-cited">已引用</span>' if entry["cited"] else ""
        text = (f'<blockquote class="qr-evidence-text">{markup(entry["text"])}</blockquote>'
                if entry["text"] is not None else '<p class="qr-note">摘录的公开展示许可未确认，可打开原论文核对。</p>')
        pieces.append(f'''<details class="qr-evidence-item"><summary><strong>{markup(entry["citation_id"])}</strong>
            <span>{markup(summary)}</span>{marker}</summary>
            {text}{sources_html(entry["sources"])}</details>''')
    return "".join(pieces)


def hits_html(hits):
    body = "".join(f'''<tr><td>{hit['rank']}</td><td>{markup(hit['title'])}
        <span>{markup(hit['version_id'])} · PDF 页 {', '.join(map(str, hit['page_numbers']))}</span></td>
        <td>{hit['score']:.3f}</td></tr>''' for hit in hits)
    return f'''<div class="qr-table-scroll"><table class="qr-hits"><thead><tr><th scope="col">排名</th><th scope="col">论文及位置</th>
        <th scope="col">相似度</th></tr></thead><tbody>{body}</tbody></table></div>'''


def comparison_claim(claim):
    ids = "、".join(claim["evidence"])
    condition = f'<span>必要条件 · {markup(claim["condition"])}</span>' if claim["condition"] else ""
    return (f'<div class="qr-compare-claim"><span>第 {claim["unit"]} 条 · {markup(DIMENSION_LABELS[claim["dimension"]])}'
            f' · arXiv:{markup(claim["paper_version"])} · {markup(ids)}</span>'
            f'<p>{markup(claim["text"])}</p>{condition}</div>')


def render_comparison(comparison, titles):
    for paper in comparison["papers"]:
        version = paper["version_id"]
        title = titles.get(version, version)
        st.html(f'<h3 class="qr-paper-heading">{markup(title)}</h3>')
        if paper["claims"]:
            st.html("".join(comparison_claim(claim) for claim in paper["claims"]))
        missing = ", ".join(DIMENSION_LABELS[dimension] for dimension in paper["insufficient_dimensions"])
        if missing:
            note(f"证据不足的维度 · {missing}")

    for link in comparison["links"]:
        kind = "共同点" if link["kind"] == "common" else "差异"
        st.html(f'<h3 class="qr-paper-heading">{kind} {link["id"]}</h3>')
        with st.expander("核对两侧论断与引用", expanded=True):
            st.html(comparison_claim(link["a"]) + comparison_claim(link["b"]))
            basis = " · ".join(f"{BASIS_LABELS[key]} {BASIS_STATES[value]}" for key, value in link["basis"].items())
            note(basis)
    status = comparison["comparability"]["status"]
    note({"matched_pairs": "已列出的同口径配对有明确的噪声模型、设置和指标依据。",
          "different_basis": "核验发现两侧比较口径存在差异。",
          "not_established": "同口径可比性尚无充分证据。"}[status])


def render_paper_evidence(assembled, *, published, expanded=True):
    columns = st.columns(2, gap="medium")
    for side, paper, column in zip(("A", "B"), assembled["per_paper"], columns, strict=True):
        version = paper["version_id"]
        entries = [entry for entry in assembled["registry"] if entry["sources"][0]["version_id"] == version]
        with column:
            with st.expander(f"论文 {side} 原文证据 · {version} · {len(entries)} 条", expanded=expanded):
                note(paper["title"])
                if not published:
                    missing = [DIMENSION_LABELS[key] for key, value in paper["dimensions"].items()
                               if value["status"] != "source_text_found"]
                    if missing:
                        note(f"证据不足的维度 · {'、'.join(missing)}")
                if entries:
                    st.html(registry_html(entries, show_locations=True))
                else:
                    note("该论文没有可用的原文证据。")
    if not published:
        note("同口径可比性待核验 · 当前页面仅显示检索证据。")


def render_references(citations):
    versions = {}
    for citation in citations:
        for source in citation.get("sources", ()):
            row = versions.setdefault(source["version_id"], {"title": source["title"], "pages": {}})
            row["pages"][source["page_number"]] = source["url"]
    if not versions:
        return
    items = []
    for version, row in versions.items():
        pages = " ".join(source_link(url, f"第 {page} 页") for page, url in sorted(row["pages"].items()))
        items.append(f'<li><strong>{markup(row["title"])}</strong>'
                     f'<div><span>arXiv:{markup(version)}</span> {pages}</div></li>')
    st.html(f'<section class="qr-references" aria-label="参考文献"><h4>参考文献</h4><ul>{"".join(items)}</ul></section>')


def render_result(result, *, chat=False):
    answer = result["answer"]
    assembled = result.get("tool_output")
    comparing = result.get("task") == "compare"
    candidate_format_error = (answer or {}).get("reason") == "invalid_candidate_claim"
    if chat:
        note("文献科研回答")
    else:
        st.subheader("本次研究", anchor=False)
    version = result["inputs"].get("paper")
    scope = " · ".join(result["inputs"]["papers"]) if comparing else ("arXiv:" + version if version else "全库")
    if not chat:
        note(f"{scope} · 耗时 {result['elapsed_seconds']:.2f} 秒 · "
             f"语言模型请求 {result['model_requests']} 次")
    if result.get("error"):
        error = result["error"]["reason"]
        note(f"{'生成或核验失败' if assembled else '检索失败'} · {error}", error=True)
    if answer and answer["status"] in {"answer", "partial"}:
        state = "完整回答已通过自动核验" if answer["status"] == "answer" else "部分回答已通过自动核验"
        tone = "verified" if answer["status"] == "answer" else "partial"
        st.html(f'<p class="qr-verdict qr-{tone}" role="status">{state}</p>')
        if comparing and "comparison" in answer:
            render_comparison(answer["comparison"], {paper["version_id"]: paper["title"] for paper in assembled["per_paper"]})
        elif not comparing and chat:
            st.markdown(answer["answer"])
        elif not comparing:
            with st.container(key="qr_answer"):
                st.markdown(answer["answer"])
        if answer.get("question_followup"):
            note(answer["question_followup"])
        render_references(answer.get("citations", ()))
    elif answer and answer["status"] == "pending_subset_verification":
        note("候选子集待重新核验 · 未发布科研回答")
    elif answer:
        reason = answer.get("reason") or answer["verification_status"]
        note(f"未发布科研回答 · {STATUS_TEXT.get(reason, reason)}", error=True)
        if candidate_format_error and assembled and assembled.get("registry"):
            note("可展开下方的原文证据，核对本轮已经检索到的片段。")
    elif assembled and assembled["status"] == "no_admissible_evidence":
        note("未找到符合证据要求的原文。未生成科研回答。")
    elif not result["inputs"]["live"] and assembled:
        note("仅检索 · 未生成科研回答，未执行科学核验。")

    needs_confirmation = (answer and answer["status"] not in {"answer", "partial"}) or (
        assembled and assembled["status"] == "no_admissible_evidence"
    )
    explanation = (answer or {}).get("refusal_explanation")
    if explanation:
        note(explanation)
    elif needs_confirmation and not result.get("error") and (answer or {}).get("status") != "error":
        question = result["inputs"].get("question")
        detail = f"问题：{question}" if question else ""
        note(f"{scope}的证据尚无法确认本轮所问的结论。{detail}")

    recheck = result.get("subset_recheck")
    independent_review = result.get("independent_scientific_review")
    if answer or independent_review or recheck:
        with st.expander("核验详情"):
            if answer and answer.get("verification_status"):
                state = answer["verification_status"]
                note(f"核验状态 · {VERIFICATION_LABELS.get(state, state)}")
            if candidate_format_error:
                note("错误码 · invalid_candidate_claim")
            for issue in (answer or {}).get("claim_issues", []):
                code = issue["reason"]
                label = f"{ISSUE_TEXT[code]}（{code}）" if code in ISSUE_TEXT else code
                ids = "、".join(issue["evidence"]) or "无已绑定证据"
                note(f"第 {issue['unit']} 条论断 · {label} · {ids}", error=True)
            issues = {issue["reason"] for issue in (answer or {}).get("claim_issues", [])}
            remaining_reasons = [reason for reason in (answer or {}).get("verification_reasons", []) if reason not in issues]
            if remaining_reasons:
                note(f"科学核验 · {'、'.join(remaining_reasons)}", error=True)

            if independent_review:
                note("独立人工科学审核待完成" if independent_review == "pending"
                     else f"独立人工科学审核 · {independent_review}")
            if recheck and recheck["status"] == "pending":
                ids = "、".join(map(str, recheck["units"]))
                note(f"待重新核验的论断 · {ids}。需要另行授权的模型核验请求 {recheck['required_model_requests']} 次。")

    if assembled and comparing:
        render_paper_evidence(assembled, published=bool(answer and "comparison" in answer), expanded=not chat)
    elif assembled:
        registry = assembled["registry"]
        cited = [entry for entry in registry if entry["cited"]]
        if cited:
            with st.expander(f"最终回答引用 · {len(cited)} 条"):
                st.html(registry_html(cited))
        uncited = [entry for entry in registry if not entry["cited"]]
        if uncited:
            label = "其他原文证据" if cited else "原文证据"
            with st.expander(f"{label} · {len(uncited)} 条"):
                st.html(registry_html(uncited))
        hits = assembled["hits"]
        if hits:
            with st.expander(f"检索候选 · {len(hits)} 个 Chunk"):
                st.html(hits_html(hits))
    if not chat:
        note(f"本地回执 · {Path(result['artifact']).parent.name} / tool_call.json")


def clear_research_session():
    st.session_state["research_session"] = ResearchSession()
    for key in ("chat_transcript", "chat_prompt", "answer_mode", "chat_retrieve_only",
                "compare_a", "compare_b", "compare_question", "compare_mode", "compare_result", "paper_search_result",
                "paper_search_query"):
        st.session_state.pop(key, None)
    st.session_state["qr_navigation"] = "科研对话"


def record_chat(session, question, result):
    session.record(question, result)
    st.session_state.setdefault("chat_transcript", []).append((question, result))


def render_user(question):
    with st.chat_message("user"):
        st.html(f'<p class="qr-user-text">{markup(question)}</p>')


def render_chat_turn(question, result):
    render_user(question)
    with st.chat_message("assistant"):
        if "chat_error" in result:
            note(result["chat_error"], error=True)
            return
        if result.get("replay"):
            note("历史回执回放 · 本次未调用模型")
        render_routed_output(result, chat=True)
        with st.expander("工具调用与耗时"):
            note(f"{TASK_LABELS.get(result.get('route_task', result['task']), result['task'])} · {result['tool']}")
            inputs = result.get("inputs", {})
            papers = inputs.get("papers") or ([inputs["paper"]] if inputs.get("paper") else inputs.get("paper_ids", []))
            if papers:
                origin = " · 继承会话" if inputs.get("paper_source") == "session" else ""
                note(f"论文版本 · {'、'.join(papers)}{origin}")
            if result.get("elapsed_seconds") is not None:
                elapsed_label = "原运行耗时" if result.get("replay") else "实际耗时"
                note(f"{elapsed_label} {result['elapsed_seconds']:.2f} 秒 · 模型请求 {result['model_requests']} 次")
            if "routing_artifact" in result:
                note(f"任务识别 {result['routing_model_requests']} 次 · {Path(result['routing_artifact']).parent.name}")
            note(f"本地回执 · {Path(result['artifact']).parent.name}")


def render_chat(workspace, session):
    transcript = st.session_state.get("chat_transcript", [])
    if transcript:
        page_header("科研对话")
    else:
        page_header("科研对话", "围绕量子计算提问，或指定论文版本沿引用核对原文。", welcome=True)
        if workspace:
            corpus_metrics(workspace.stats)
    papers = session.comparison_papers or ((session.paper,) if session.paper else ())
    if papers:
        note(f"当前研究论文 · {'、'.join(papers)}")
    if not transcript and workspace:
        with st.container(key="qr_examples"):
            st.subheader("试试这些问题", anchor=False)
            for index, (column, (label, question)) in enumerate(zip(st.columns(3), EXAMPLE_QUESTIONS, strict=True)):
                with column:
                    st.button(f"**{label}**\n\n{question}", key=f"qr_example_{index}", width="stretch",
                              on_click=st.session_state.update, args=({"chat_prompt": question},))
    elif workspace is None:
        note("知识库未就绪。展开侧栏的「运行环境」查看原因。", error=True)
    for question, result in transcript:
        render_chat_turn(question, result)

    message = st.chat_input("输入科研问题", max_chars=1600, key="chat_prompt", disabled=workspace is None)
    if not message or not message.strip():
        return
    question = message.strip()
    render_user(question)
    mode = st.session_state["answer_mode"]
    live = mode != AnswerMode.LITERATURE or not st.session_state.get("chat_retrieve_only", False)
    with st.chat_message("assistant"):
        with st.status("正在处理科研任务…" if live else "正在检索原文…", expanded=False):
            try:
                result = workspace.answer_dialogue(question, session, mode=mode, live=live)
            except (QueryError, ValueError, OSError, RuntimeError) as exc:
                st.session_state.setdefault("chat_transcript", []).append((question, {"chat_error": str(exc)}))
            else:
                record_chat(session, question, result)
    st.rerun()


def render_paper_search(workspace):
    page_header("论文检索", "按题名、关键词或 arXiv 版本查找论文，并查看全文是否已入库。")
    with st.form("paper_search"):
        query = st.text_input("检索词", placeholder="例如 2604.27824v1", max_chars=400, key="paper_search_query")
        submitted = st.form_submit_button("检索论文", type="primary", disabled=workspace is None)
    if submitted:
        st.session_state.pop("paper_search_result", None)
        query = query.strip()
        if not query:
            note("请输入论文检索关键词。", error=True)
        else:
            with st.spinner("正在查找论文…"):
                try:
                    st.session_state["paper_search_result"] = workspace.search_papers(query)
                except (QueryError, ValueError, OSError, RuntimeError) as exc:
                    note(str(exc), error=True)
    if "paper_search_result" in st.session_state:
        render_routed_output(st.session_state["paper_search_result"])


def render_compare_page(workspace, load_error, session):
    page_header("论文比较", "选定两篇论文与比较维度，逐侧查看可定位的原文。")
    options = workspace.paper_options if workspace else []

    def label(version):
        return f"{version} · {workspace.titles[version]}"

    with st.container(key="qr_composer", border=True):
        first, second = st.columns(2, gap="medium")
        with first:
            paper_a = st.selectbox("论文 A", options, index=None, placeholder="搜索题名或 arXiv ID", format_func=label, key="compare_a")
        with second:
            paper_b = st.selectbox("论文 B", options, index=None, placeholder="搜索题名或 arXiv ID", format_func=label, key="compare_b")
        question = st.text_area("比较问题", height=104, placeholder="例如，两篇论文的实验设置与性能指标是否可比？", key="compare_question")
        mode = st.radio("比较模式", ("仅检索", "真实回答"), horizontal=True, key="compare_mode")
        if mode == "真实回答":
            note("点击「开始比较」后将使用本机模型，最多执行一次生成和一次科学核验。")
        submitted = st.button("开始比较", type="primary", disabled=workspace is None)
    if load_error:
        note(load_error, error=True)
    if submitted:
        st.session_state.pop("compare_result", None)
        with st.spinner("正在检索两篇论文…" if mode == "仅检索" else "正在检索并核验比较…"):
            try:
                result = workspace.compare(question, (paper_a, paper_b), live=mode == "真实回答")
                record_chat(session, question.strip(), result)
                st.session_state["compare_result"] = result
                st.rerun()
            except (QueryError, OSError) as exc:
                note(str(exc), error=True)
    if "compare_result" in st.session_state:
        render_routed_output(st.session_state["compare_result"])


def render_routed_output(result, *, chat=False):
    if result["task"] == TaskType.GENERAL_KNOWLEDGE:
        knowledge = result["knowledge"]
        st.subheader("基础知识回答", anchor=False)
        note(GENERAL_NOTICE)
        if knowledge["status"] == "answered":
            st.markdown(knowledge["text"])
        elif knowledge["status"] == "scope_required":
            note("本轮需要文献证据，请选择文献研究或将问题改写为通用概念。", error=True)
        else:
            note(f"基础知识回答未完成 · {knowledge['reason']}", error=True)
        if not chat:
            note(f"语言模型生成请求 {result['model_requests']} 次 · 本地回执 {Path(result['artifact']).parent.name}")
        return
    if "answer" in result:
        render_result(result, chat=chat)
        return
    output = result["tool_output"]
    title = f"检索结果 · {len(output['matches'])} 篇" if result["task"] == TaskType.FIND else TASK_LABELS[result["task"]]
    st.subheader(title, anchor=False)
    if result["task"] == TaskType.INSPECT_SOURCE:
        note(f"arXiv:{output['version_id']} · PDF 第 {output['page']} 页")
        st.html(f'<p class="qr-note">{source_link(output["pdf_url"], "打开原文物理页")}</p>')
        return
    if not output["matches"]:
        note("没有匹配结果。")
    for match in output["matches"]:
        if result["task"] == TaskType.FIND:
            text = source_link(match.get("source_url"), match["title"])
            status = "全文已入库" if match["fulltext_status"] == "technically_admitted" else (
                "书目与摘要 · 全文未入库" if match.get("abstract") else "仅书目记录"
            )
            st.html(f'<article class="qr-search-hit"><h3>{text}</h3><div><span>arXiv:{markup(match["version_id"])}</span>'
                    f'<span class="qr-source-status">{status}</span></div></article>')
        else:
            st.html(f'<div class="qr-compare-claim"><p>{markup(match["question"])}</p>'
                    f'<p>{markup(match["answer"])}</p></div>')


def main():
    st.set_page_config(page_title="QResearch-Agent · 量子计算科研助手", layout="wide")
    st.html(CSS)
    workspace, load_error = None, None
    with st.spinner("正在校验 Data-2.2 知识库…"):
        try:
            workspace = workspace_resource()
        except (OSError, ImportError, KeyError, RuntimeError, ValueError) as exc:
            load_error = f"初始化知识库失败 · {exc}"
    if "research_session" not in st.session_state:
        st.session_state["research_session"] = ResearchSession()
    session = st.session_state["research_session"]
    page = sidebar(workspace, load_error)
    if page == "论文比较":
        render_compare_page(workspace, load_error, session)
    elif page == "论文检索":
        render_paper_search(workspace)
    else:
        render_chat(workspace, session)


if __name__ == "__main__":
    main()
