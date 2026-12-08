# RAG 开源对标

按下列固定提交读取源码。每节分别记录源码、论文或开发文档、可迁移做法及其限制。本文归纳设计，工程实现使用本项目已有组件。

## LlamaIndex

实读 `CitationQueryEngine`、`_create_citation_nodes`、`CITATION_QA_TEMPLATE`、`CITATION_REFINE_TEMPLATE` 和 `retrieve`。默认检索节点经 splitter 生成更细文本，按返回顺序在提示中编号。当前文字路径明确移除父节点 ID 和字符偏移，防止将父节点位置误赋予拆分后的子节点。QA 使用编号来源生成正文，refine 可在后续上下文中修订。许可证 MIT。引用引擎的对应资料采用开发文档，未找到该类专属论文。 [固定版本](https://github.com/run-llama/llama_index/tree/6c0bca0a5ec8d7e7d94ada51ed24e73c0c4268ba) · [模板](https://github.com/run-llama/llama_index/blob/6c0bca0a5ec8d7e7d94ada51ed24e73c0c4268ba/llama-index-core/llama_index/core/query_engine/citation_query_engine.py#L39) · [节点映射](https://github.com/run-llama/llama_index/blob/6c0bca0a5ec8d7e7d94ada51ed24e73c0c4268ba/llama-index-core/llama_index/core/query_engine/citation_query_engine.py#L322) · [许可证](https://github.com/run-llama/llama_index/blob/6c0bca0a5ec8d7e7d94ada51ed24e73c0c4268ba/LICENSE) · [开发文档](https://developers.llamaindex.ai/python/examples/query_engine/citation_query_engine/)

QResearch 的约 512 token 块用于召回，引用使用块内已有句子、段落和跨页条件组。继续盲切会丢失定理条件或造出错误偏移。引用编号应映射到检索命中的实际 span 集合。程序检查 ID、定位和哈希，语义核验判断论断、数值、范围及多证据合起来能否支持结论。

## PaperQA2

实读 `Docs.retrieve_texts`、`aget_evidence`、`aquery`，以及 `Context`、`PQASession`、相关 `AnswerSettings` 和 `qa_prompt`。证据准备可检索、逐段摘要打分、筛除无关上下文并去重。摘要可配置跳过。生成拿到序列化上下文和合法文本键，按键引用。会话保存上下文、原始答案、引用映射与用量。证据为空时给出缺证反馈。许可证 Apache-2.0。 [固定版本](https://github.com/Future-House/paper-qa/tree/c692d0dfeac4a0296599f7fe21a253a58b7ac12a) · [证据与生成](https://github.com/Future-House/paper-qa/blob/c692d0dfeac4a0296599f7fe21a253a58b7ac12a/src/paperqa/docs.py#L492) · [引用提示](https://github.com/Future-House/paper-qa/blob/c692d0dfeac4a0296599f7fe21a253a58b7ac12a/src/paperqa/prompts.py#L38) · [配置](https://github.com/Future-House/paper-qa/blob/c692d0dfeac4a0296599f7fe21a253a58b7ac12a/src/paperqa/settings.py#L95) · [会话](https://github.com/Future-House/paper-qa/blob/c692d0dfeac4a0296599f7fe21a253a58b7ac12a/src/paperqa/types.py#L238) · [许可证](https://github.com/Future-House/paper-qa/blob/c692d0dfeac4a0296599f7fe21a253a58b7ac12a/LICENSE) · [PaperQA2 论文](https://arxiv.org/abs/2409.13740)

借鉴可引用键、原始草稿和用量分开记录。项目先用已有排序、正文准入、跨度去重和上下文预算筛选。逐段摘要会增加请求，也可能改写条件或数值，留待评估。

## Ai2 Scholar QA

实读 `ScholarQA.step_select_quotes`、`step_clustering`、`extract_quote_citations`、`step_gen_iterative_summary` 和 `generate_report`。流水线先取每篇的相关原句，聚类规划综述，再将引用映射信息供分段生成，最后调用 `get_json_summary` 整理引文并交给 `postprocess_json_output` 钩子。当前基类中的后处理钩子为 `pass`。实读 `MultiStepQAPipeline`、`get_json_summary` 和相应提示。许可证 Apache-2.0。 [固定版本](https://github.com/allenai/ai2-scholarqa-lib/tree/19e6827ba9e7fe05068624d0851f38cd74ff5efc) · [编排与证据提取](https://github.com/allenai/ai2-scholarqa-lib/blob/19e6827ba9e7fe05068624d0851f38cd74ff5efc/api/scholarqa/scholar_qa.py#L170) · [引用映射与钩子](https://github.com/allenai/ai2-scholarqa-lib/blob/19e6827ba9e7fe05068624d0851f38cd74ff5efc/api/scholarqa/scholar_qa.py#L437) · [多步生成](https://github.com/allenai/ai2-scholarqa-lib/blob/19e6827ba9e7fe05068624d0851f38cd74ff5efc/api/scholarqa/rag/multi_step_qa_pipeline.py#L63) · [JSON 整理](https://github.com/allenai/ai2-scholarqa-lib/blob/19e6827ba9e7fe05068624d0851f38cd74ff5efc/api/scholarqa/postprocess/json_output_utils.py#L119) · [提示](https://github.com/allenai/ai2-scholarqa-lib/blob/19e6827ba9e7fe05068624d0851f38cd74ff5efc/api/scholarqa/llms/prompts.py#L1) · [许可证](https://github.com/allenai/ai2-scholarqa-lib/blob/19e6827ba9e7fe05068624d0851f38cd74ff5efc/LICENSE) · [ACL 论文](https://aclanthology.org/2025.acl-demo.49/)

借鉴先选证据、再生成。当前 4096 token 单轮问题可让程序预选来源，生成时同步绑定每条论断与少量编号。聚类、分节综述、逐篇模型抽取和模糊归因增加成本，且模糊匹配无法证明 PDF 字符跨度准确。

## OpenScholar

实读 `OpenScholar.generate_response`、`get_feedback`、两个 `edit_with_feedback` 路径、`insert_attributions_posthoc`、`run` 和提示。生成上下文组织为带编号的 passages，反馈可触发只编辑或补充检索再编辑。编排控制初步证据数量、单篇数量及反馈迭代，保存中间文本并累计成本。许可证 Apache-2.0。 [固定版本](https://github.com/AkariAsai/OpenScholar/tree/0e9b8fb912273d3dae39e593da86e4f6d3bf8de1) · [带引文生成](https://github.com/AkariAsai/OpenScholar/blob/0e9b8fb912273d3dae39e593da86e4f6d3bf8de1/src/open_scholar.py#L173) · [反馈与局部修订](https://github.com/AkariAsai/OpenScholar/blob/0e9b8fb912273d3dae39e593da86e4f6d3bf8de1/src/open_scholar.py#L257) · [归因](https://github.com/AkariAsai/OpenScholar/blob/0e9b8fb912273d3dae39e593da86e4f6d3bf8de1/src/open_scholar.py#L450) · [提示](https://github.com/AkariAsai/OpenScholar/blob/0e9b8fb912273d3dae39e593da86e4f6d3bf8de1/src/instructions.py#L173) · [许可证](https://github.com/AkariAsai/OpenScholar/blob/0e9b8fb912273d3dae39e593da86e4f6d3bf8de1/LICENSE) · [对应论文](https://arxiv.org/abs/2411.14199)

借鉴独立保存初稿与核验结论。暂缓迭代反馈、外部检索、重排和后补引用。当前实验只允许一次证据约束生成与一次核验。

## ALCE

实读 `eval.py` 的 `compute_autoais`、`_run_nli_autoais`、`compute_claims`。先按句读取编号并检查引用数组范围，再用 AutoAIS 判断引用集能否联合支持目标句。citation recall 对目标句计联合支持。citation precision 额外判断某个来源是否单独支持或对联合支持是否必需。许可证 MIT。 [固定版本](https://github.com/princeton-nlp/ALCE/tree/246c476a4edfc564266b7346b6e29ef4861ae937) · [AutoAIS 与编号](https://github.com/princeton-nlp/ALCE/blob/246c476a4edfc564266b7346b6e29ef4861ae937/eval.py#L267) · [联合及边际支持](https://github.com/princeton-nlp/ALCE/blob/246c476a4edfc564266b7346b6e29ef4861ae937/eval.py#L301) · [许可证](https://github.com/princeton-nlp/ALCE/blob/246c476a4edfc564266b7346b6e29ef4861ae937/LICENSE) · [EMNLP 论文](https://aclanthology.org/2023.emnlp-main.398/)

本项目单列引用可解析率、论断支持、引用覆盖和问答正确性。合法 ID 只证明来源存在。引用相关性、语义蕴含、条件覆盖以及每条关键主张是否得到足够支持仍单独评价。无独立标签时指标为 pending。AutoAIS 属于离线评价，用其思路设计指标。

## RARR

实读 `run_editor_one_instance`、`run_agreement_gate`、`run_rarr_editor` 和 `select_evidences`。先构造研究问题并搜索，Agreement Gate 判断证据是否与候选矛盾，必要时对当前文本局部编辑，最后选覆盖问题的证据。固定提交中常见许可证路径未能核实，代码只作阅读对照。 [固定版本](https://github.com/anthonywchen/RARR/tree/51a1a10fe5bada837a368f98cb55288ac5168c9e) · [编排](https://github.com/anthonywchen/RARR/blob/51a1a10fe5bada837a368f98cb55288ac5168c9e/run_editor_sequential.py#L41) · [Agreement Gate](https://github.com/anthonywchen/RARR/blob/51a1a10fe5bada837a368f98cb55288ac5168c9e/utils/agreement_gate.py#L36) · [修订](https://github.com/anthonywchen/RARR/blob/51a1a10fe5bada837a368f98cb55288ac5168c9e/utils/editor.py#L30) · [证据选择](https://github.com/anthonywchen/RARR/blob/51a1a10fe5bada837a368f98cb55288ac5168c9e/utils/evidence_selection.py#L56) · [ACL 论文](https://aclanthology.org/2023.acl-long.910/)

借鉴保留已正确且有用的内容。删除或改写失败论断可能同时抹掉定理前提，或留下脱离问题的事实。首版允许所有现有候选论断通过且仅回答部分问题的结果。存在未通过的论断时整份拒答，保留候选供内部诊断。

## RAGChecker

实读 `RAGChecker.extract_claims`、`check_claims`、`evaluate` 和 `metrics.py` 的指标依赖。按检索上下文、参考答案和回答提取或核对论断。Claim Recall、Context Precision 区分召回覆盖和引入噪声，Faithfulness 和 Hallucination 等评估生成与上下文的关系。许可证 Apache-2.0。 [固定版本](https://github.com/amazon-science/RAGChecker/tree/6091f08c00e676e87a970f2aeb4a23a484746348) · [论断与核验](https://github.com/amazon-science/RAGChecker/blob/6091f08c00e676e87a970f2aeb4a23a484746348/ragchecker/evaluator.py#L89) · [指标](https://github.com/amazon-science/RAGChecker/blob/6091f08c00e676e87a970f2aeb4a23a484746348/ragchecker/metrics.py#L1) · [许可证](https://github.com/amazon-science/RAGChecker/blob/6091f08c00e676e87a970f2aeb4a23a484746348/LICENSE) · [对应论文](https://arxiv.org/abs/2408.08067)

本项目沿用冻结 20 题和 Oracle/Dense 诊断路线，分别记录库内覆盖、召回覆盖、上下文保留、错误论断、误拒和误放。参考答案和人工判定留在评价侧，当前未部署其评价模型。

