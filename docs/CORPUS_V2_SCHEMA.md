# 科研语料 V2 字段与准入

V2 从已有的 V0.2.5 产物读取实际 PDF、版本、页码及解析证据。默认从五篇基准开始，使用 PyMuPDF 作为正文来源。MinerU 和 Docling 的公式候选在记录中保留各自来源。三档均采用相同的人工公式准入规则。

| 文件 | 内容 |
|---|---|
| documents.jsonl | 通过所选文本策略的物理页，含稳定 doc_id、精确版本、PDF SHA-256、正文、内容块、bbox、页尺寸和质量级别 |
| equations.jsonl | 人工对照 PDF 后明确放行的公式。保留审核后的 LaTeX、审核人、理由、候选 ID 和物理位置 |
| review_queue.jsonl | 待核验正文页、待补专业解析的高风险页、公式候选及已有基准样本提示 |
| rejected_records.jsonl | 缺少可用正文的页、含抽取错误的页，以及人工明确拒绝的公式及其理由 |
| manifest.json | profile、版本口径、解析来源、缓存工件哈希、许可证分布、各文件 SHA-256 和数据行数 |

## 文本质量配置

| 配置 | 自动准入规则 |
|---|---|
| exploratory | 接纳非空且成功提取的正文，保留字形、公式或版面告警 |
| standard | 隔离疑似乱码、替换字符、私有区字形等明显文本风险 |
| strict_scientific | 进一步隔离疑似字形损失、双栏顺序告警、缺少块坐标和疑似扫描页 |

接受状态是 accepted 或 accepted_with_warning。需要隔离的文本页为 needs_review，失败或空内容为 rejected。公式密集且结构可靠的正文可以带告警进入 documents.jsonl，evidence_scope 明确为 ordinary_text。

## 物理证据及人工决定

正文 ID 继续使用 arxiv:精确版本:p物理页。各解析来源包含 PDF SHA-256、解析器名称与版本、模型指纹、解析配置哈希、paper.json SHA-256 及相对工件位置。bbox 采用物理页面 CropBox 左上原点的 points。旧版输出中的 source_reference 保留原始坐标和索引。

公式 candidate_id 绑定到精确 PDF、解析工件、布局块、识别式和坐标。解析模型变更或工件内容变更后，原候选上的决定会被拒绝。仅移动工件路径不改变 candidate_id。MinerU 与 Docling 的几何关联要求同一版本、同一 PDF 哈希、同一物理页、双方互为唯一优选、bbox IoU 至少 0.55，领先下一候选至少 0.12。same_token_sequence 只表示按现有轻量规范化后的字面一致性。

人工审核后可另建本地 JSONL。以下是格式示例，实际使用审核队列中完整的 candidate_id，并把 verified_latex 填成经 PDF 证据确认的完整表达式。

~~~json
{"candidate_id":"eqc-完整候选ID","decision":"approved","reviewer":"审核人","reason":"已对照原 PDF 确认公式和位置","verified_latex":"x^{-1}"}
~~~

拒绝时使用 rejected 并填写原因。缺页码或有效物理框的候选不能放行。同一组已关联候选仅允许放行其中一个。V0.2.5 已冻结的页码和式号用于优先排审，benchmark_sample_hints 与人审结果分开。

## 构建与校验

在已合入 V0.2.5 的目录执行。默认 data-dir 和 parser-dir 均为项目 data/corpus。若使用独立解析缓存，传入含 processed/parsers 的根作为 parser-dir。

~~~bash
python -m ingestion.corpus_builder build --profile standard
python -m ingestion.corpus_builder build --profile strict_scientific --workspace .qresearch-parser-output
python -m ingestion.corpus_builder verify .qresearch-parser-output/exports/v2
python -m ingestion.corpus_builder build --profile strict_scientific --approvals reviewed-local.jsonl
~~~

构建只读现有 PDF 与解析缓存，写入新路径 exports/v2。写出各 JSONL 后发布 manifest，校验会检查混合快照、哈希或大小不匹配。相同输入、配置、工件位置与审核记录可复跑到同一 snapshot_id。缺部分指定版本或 P0 页时返回 3 并记录范围。证据格式错误、审批失效或校验失败返回 1。
