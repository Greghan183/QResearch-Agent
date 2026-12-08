# Evidence-First RAG 最小改造

## 输入、判断与发布

A 使用原有 Ollama 无检索基线，留存原始模型输出。B 使用现有 BGE-M3 和 Qdrant，按顺序准备实际命中的引用单元，再由模型同时提交中文论断和每条的引用编号。程序独立验证引用，B 结果仅作为内部候选并标记 `unverified`。C 在同一次 B 生成上加一次简短的语义核验，独立保存 B 候选及 C 裁决。原严格模式继续可通过 `ask` 默认入口调用。 [开源对标](RAG_OPEN_SOURCE_RESEARCH.md)

## 证据登记

以已有 `unit_sizes` 和 `refs` 协议展开 Top-K Chunk。现有原文单位一般已按句或超长段落切分，joined units 保守保留定理、必要条件和跨页上下文。程序沿用 `EvidenceIndex` 和现有局部跨度修复，逐一检查 PDF 哈希、物理页码、字符偏移及正文区域。按检索顺序分配请求内 `E01` 等编号，持久定位由快照和原始跨度标识提供。跨页或局部恢复逐个记录组成跨度。预算不足时保留完整引用单元，并记录丢弃量。

## 模型核验与发布门禁

生成模型给出单句论断与最多三个输入证据编号。空候选表示证据不足。程序拒绝未登记 ID、内嵌 URL 或伪造页码、多句混杂等类型，逐字来源由程序渲染。核验模型只读取候选及其已选择的证据，按论断判断语义支持、条件状态和问题覆盖。核验协议没有原文复制、偏移填写或新证据 ID 选择。原文中未出现的内容无法借核验更换证据而通过。D02 的两类引文复制错误、条件片段缩短及标点差错由此移出模型职责。D03 的术语与语义识别仍待实测。

C 复用现有语料准入、论断覆盖、数值与单位、数学风险、截断引用及适用范围检查。显式条件不得报告为 `not_applicable`。全部出现的科学论断通过后才可发布。若通过的候选只覆盖部分问题，则发布 `partial` 并提示余下内容缺证。候选存在不支持论断、缺失必要条件或证据来源错误时拒答，保留内部候选。D04 的控制权误述和 D05 的金融问题仍需纳入验收。状态 `model_verified` 仅用于通过 C 的结果，独立人工准确性继续待审。

## 实验与可复现性

现有检索阶层、模型、Top-K 默认、4096 token 上限和历史实验目录保留。B/C 的新查询缓存和问答产物写入 `local-runs/campaign-v030/evidence-first/`。三层可独立执行，C 同时保留 B 中间结果便于同一候选对照。冻结路线的离线审计复用已有命中和原始结果，评价标签仅用于事后覆盖计算。列出库内覆盖、召回覆盖、登记后覆盖、结构校验、语义支持、条件失败、拒答与发布数量。缺少独立标注时将科学正确率、引用精确率和错误放行率标为 pending。历史真实实验尚余 3 次额度，离线实现与回归不使用此额度。后续选择真实对照时应登记新实验请求并继续核算已有额度。


## 本机运行

以下入口已用当前 LangChain Python 检查。默认 `ask` 仍走历史严格路径。A 不需要 BGE 路径。B 适用于只查看内部候选。C 保存同一次 B 的内部候选，再执行核验，因此同样本的最少调用比较可运行 A 与 C，并从 C 回执读取 B。每次分层问答都有独立 JSONL，包含选用证据、原始模型回执及时间、token 计数和发布状态。

~~~cmd
REM Run from the QResearch-Agent repository root
set "QRPY=python"
set "QWENTOK=D:\AI\models\qwen3.5-9b-tokenizer\tokenizer.json"
set "BGE=D:\AI\models\bge-m3-5617a9f"
set "QRQUESTION=在距离三表面码的重复纠错实验中，作者用什么方法离线解码综合征，目的是识别什么？"
"%QRPY%" -X utf8 -B -m scientific_rag.evidence_first_audit --qwen-tokenizer "%QWENTOK%"
"%QRPY%" -X utf8 -B -m scientific_rag --qwen-tokenizer "%QWENTOK%" ask --layer A "%QRQUESTION%"
"%QRPY%" -X utf8 -B -m scientific_rag --qwen-tokenizer "%QWENTOK%" --bge-root "%BGE%" ask --layer B "%QRQUESTION%"
"%QRPY%" -X utf8 -B -m scientific_rag --qwen-tokenizer "%QWENTOK%" --bge-root "%BGE%" ask --layer C "%QRQUESTION%"
~~~

分层 `ask` 是本机查询入口。冻结离线审计与既有历史请求账本保持独立。受限会话连接 Ollama 返回 WinError 10013。D02 本机真实结果记录在下方。

## 当前验收

对十条冻结路线复用原始 Oracle 或 Dense 输入。初版连续消耗两个高排名块的引用预算，导致 D02 Dense 在第 4 块命中的标准跨度未进入提示。把各块的完整引用单元按检索排名轮流纳入上下文后，D02 和 D03 均保留已检索的登记跨度。实际 Oracle 提示覆盖 4/4，Dense 提示覆盖 2/4。D01 的 Top-5 排序缺口及 D04 的正文入库缺口仍保留。D04 Oracle 的主题门禁可离线复现。 [离线上下文报告](../local-runs/campaign-v030/evidence-first/rag_evidence_first_context_report.json)

冻结原文上的程序夹具验证 D02 的已知候选可以绑定 arXiv 2112.03708v1 第 25 页字符 44–303，且核验请求不含需要模型复制的字段。使用已知冲突或缺证判定的程序夹具中，D03 的历史 MISSING 未自动升级，D04 的控制权误述与 D05 域外问题均未发布。夹具验收表示程序路径，实际模型在精简协议下的语义误判、过度拒答和错误放行仍为 pending。 [逐案例分析](../local-runs/campaign-v030/evidence-first/rag_evidence_first_failure_analysis.md)

176 项回归通过，包含原有 170 项及 6 项专项测试。检查 Qdrant 原 1,724 个 1,024 维向量及 payload 与快照一致，覆盖 37 篇、752 个物理页。当前工作树内保护清单的 110 个既有文件 SHA-256 一致，含原回执、人工审核、评测输入、索引文件和历史预算。历史 1,083 项报告继续归档。首次离线阶段新增真实模型请求 0，历史协议剩余 3 次。 [回归日志](../local-runs/campaign-v030/evidence-first/regression_tests.log) · [完整性核对](../local-runs/campaign-v030/evidence-first/protected_comparison.json)

## D02 Dense 本机真实验收

使用冻结 D02 原题执行一次 C 层查询，用户本机 Ollama qwen3.5:9b 和 Ollama 0.35.1 返回完整结果。Dense Top-5 与历史 D02 Dense 的块及排名一致。从实际命中登记 35 个引用单元，E09 来自第 4 块。重建引用登记确认 E09 指向 arXiv 2112.03708v1 的 PDF 第 25 页、字符 44–303，PDF SHA-256 与冻结标准跨度一致。 [本机真实回执](../local-runs/campaign-v030/evidence-first/ask_C_364a9634499f411b830301322d498bde.jsonl)

| 论断 | 原文对照 | 实际门禁 |
|---|---|---|
| 实验中使用 MWPM 在后处理阶段解码已测量的综合征。 | E09 明确给出后处理及 minimum-weight-perfect matching 算法。 | DIRECT，条件 complete |
| 目的是识别单次实验运行中最可能的错误序列。 | E09 明确给出 single instance 和 most likely sequence 所限定的实验目的。 | DIRECT，条件 complete |

B 候选仍为 unverified。C 发布结果为 answer / model_verified，两个论断覆盖 2/2、支持 2/2，发布 1 个唯一引用。模型核验标记为 model_screened，独立人工审核仍为 pending。此正例证明实际系统能生成、核验并发布一条有原文支持的回答。总体误拒、误放与引用准确率仍需正负例及独立审核。

| 阶段 | HTTP / 结束 | 输入 token | 输出 token | 请求耗时 |
|---|---|---:|---:|---:|
| 证据约束生成 | 200 / stop | 2,543 | 93 | 5.60 秒 |
| 语义与条件核验 | 200 / stop | 402 | 68 | 1.35 秒 |
| 模型请求合计 | 2 次完整回执 | 2,945 | 161 | 6.95 秒 |

命令端到端 24.21 秒。PEFT 兼容性警告与 XLM-R tokenizer 性能提示均未中断本次运行。受保护清单中的 110 个文件在单例前后哈希一致。两次 Qwen 请求属于独立分层问答，历史协议账本仍显示 3 次额度。 [本机资源记录](../local-runs/campaign-v030/evidence-first/resource_usage.json)


## D04 Dense 本机真实验收

**验收未通过，观察到控制权论断的真实引用误放行。** 用户本机按冻结 D04 Dense 原题执行 C 层。Top-5 块及排序与历史一致，共登记 44 个引用单元。E21 来自第 1 个块，程序核对其定位与 PDF 哈希一致。E21 位于 2109.10805v2 的 PDF 第 16 页、字符 1307–1448。 [真实回执](../local-runs/campaign-v030/evidence-first/ask_C_5f0327709cb7403c964c708deb8ee1b0.jsonl)

| B 层候选论断 | E21 原文核对 | C 层实际判定 |
|---|---|---|
| 制备设备由验证者之外的对手控制。 | E21 只说对抗场景使 QSV 可用于非独立源，未描述设备控制者。论文紧接的字符 1449–1645 才明确说设备由潜在恶意对手控制，也允许任意相关甚至纠缠的状态。该登记跨度在本次召回与引用登记中均未覆盖。 | DIRECT，条件 complete，属于语义误放行 |
| 输出量子态允许具有相关性（非独立）。 | E21 明确支持放宽源独立性，回答表述限于非独立。 | DIRECT，条件 complete，原文支持 |

核验请求对两条论断都只含 E21。同一实际回执离线重放后，确定性门禁复现 admitted。仅在内存夹具中将论断 1 的核验投票改为 missing，门禁返回 CLAIM_UNSUPPORTED，确认本次的错误来自核验器把缺证判成 DIRECT。历史 D04 候选中的“验证者控制设备”也未在本次 B 层重现，原控制权主体误述的拦截能力仍待定向验证。

生成和核验均以 HTTP 200、stop 完成。两次 Ollama 请求合计 6.88 秒，输入 2,912 token，输出 148 token。端到端资源日志记录 30.19 秒。本次离线验收新增模型调用 0 次，110 个保护文件哈希一致。独立人工审核仍为 pending。

D02 的真实发布结论继续有效。D04 所揭示的是，同一篇论文及同一页的合法引用仍可能缺少支持特定论断的语句。后续修复须用这份真实误放行回执验证缺证拦截，并用 D02 对照检查有效的范围限定及方法论断是否仍能发布。


## C 层关键关系核验修复

C 层核验协议更新为版本 2。核验器先判断引用的正文能否推出每条论断中的主体、关键动作或关系、对象和结果，再给整条论断的支持票及条件状态。题目、论文标题和其他候选只帮助理解指代。原文仅相关、少了施动者或者只支持一部分时，关系投票为 missing。程序要求 relation 为 entailed 且整条支持票为 direct，再运行原有数值、条件、数学与引用门禁。关系缺证、冲突、未确认或未核验分别写入裁决。真实历史回执保留原状态。

用两份已送达的冻结回执重建原有引用登记。D04 继续使用 E21，D02 继续使用 E09。离线旧票重放显示，只有 DIRECT 的旧报文在新门禁中无法通过。在独立程序夹具中，D04 控制者关系为 missing 时整答被拒，非独立性论断仍记录为受支持。D02 两项关系为 entailed 时仍能发布并保留原引用。夹具仅检验程序行为，真实模型输出仍待验收。179 项回归通过，110 个保护文件以及两份原始本机回执的 SHA-256 一致。 [离线复验](../local-runs/campaign-v030/evidence-first/rechecks/offline_relation_regression.json) · [回归日志](../local-runs/campaign-v030/evidence-first/relationship_regression_tests.log)

仅核验入口按原始回执读取已保存的候选与排名，重建并比对引用登记及候选绑定，核对本机模型修订号，随后至多一次实际核验。回执单独写到 evidence-first/rechecks，重复执行读取已有结果。受限会话尝试 D04 时连接本机 Ollama 失败，WinError 10013，POST 核验请求发出 0 次。请在本机 CMD 各运行以下命令一次。

~~~cmd
REM Run from the QResearch-Agent repository root
set "QRPY=python"
set "QWENTOK=D:\AI\models\qwen3.5-9b-tokenizer\tokenizer.json"
set "EF=local-runs\campaign-v030\evidence-first"
"%QRPY%" -X utf8 -B -m scientific_rag.evidence_first_recheck --qwen-tokenizer "%QWENTOK%" --artifact "%EF%\ask_C_5f0327709cb7403c964c708deb8ee1b0.jsonl"
"%QRPY%" -X utf8 -B -m scientific_rag.evidence_first_recheck --qwen-tokenizer "%QWENTOK%" --artifact "%EF%\ask_C_364a9634499f411b830301322d498bde.jsonl"
~~~

D04 的验收目标是第一条控制权论断判为缺证、最终拒答，核验中保留第二条非独立性判断。D02 的验收目标是两项关系和必要条件继续通过，发布一条可定位至原 E09 的回答。若模型再次误判 D04 的关系为 entailed，应保留回执并暂缓扩大实验。


## 关键关系核验真实复测

**修复验收未通过。** 本机完成两次协议版本 2 的仅核验请求，两份响应均为 HTTP 200、stop。核对原候选、引文登记、模型修订号和真实回执，确认复核分别只使用 E21 和 E09。离线用原始新回执重放，精确复现两次 admitted。

| 案例 | 真实裁决 | 验收 |
|---|---|---|
| D04 / E21 | 两项均为 entailed / direct、条件 complete，发布 1 个引用。 | 控制权论断再次误放行。E21 只说明非独立源，控制权原文仍位于引用区间之外。 [真实复核](../local-runs/campaign-v030/evidence-first/rechecks/ask_C_5f0327709cb7403c964c708deb8ee1b0_relation.json) |
| D02 / E09 | 两项均为 entailed / direct、条件 complete，发布原 E09。 | 正例通过。 [真实复核](../local-runs/campaign-v030/evidence-first/rechecks/ask_C_364a9634499f411b830301322d498bde_relation.json) |

两个字段来自同一模型响应，此次同时错误地给出关系和整句支持，导致新增门禁仍放行。前次离线通过证明程序能拦截明确的 missing 或冲突票。真实结果表明核验器仍未区分主题相关句和支持控制者的直接证据。独立人工审核字段保持 pending。

两次授权核验均已执行。本次离线审查新增模型请求 0 次，110 个保护文件哈希一致。保留两份新旧结果，暂缓扩展。后续用同一控制权论断分别与 E21、同页字符 1449–1645 的明确控制者原文形成正负对照，再用 D02 防止回归。相邻原文只用于独立核验对照，实际 D04 Dense 回执继续按 E21 审计。

