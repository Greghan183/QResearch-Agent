# Evidence-First RAG 最终验收与正式评测准备

本轮复核已有真实回执、索引和预算。冻结现有 Evidence Registry、引用式生成及紧凑核验。正式评测和小规模新增实测待授权。

## D02 首次真实成功

原始本机回执保留最终状态 `answer / model_verified / model_screened`。两项论断均为 DIRECT，覆盖 2/2，支持 2/2，条件检查 2/2，覆盖为 complete。生成候选为 unverified，核验后才发布。唯一引用 E09 位于第 4 个检索块，版本 2112.03708v1，PDF 物理第 25 页，冻结正文字符 44–303。证据确认作者用 MWPM 对实测综合征进行离线后处理，目标是推断单次实验运行中最可能的错误序列。 [原始真实回执](../local-runs/campaign-v030/evidence-first/ask_C_364a9634499f411b830301322d498bde.jsonl) · [D02 可追溯汇总](../local-runs/campaign-v030/evidence-first/final-acceptance/d02_first_success.json)

| 调用 | 输入 Token | 输出 Token | 耗时 | 完成状态 |
|---|---:|---:|---:|---|
| 生成 | 2,543 | 93 | 5.60 秒 | HTTP 200，stop |
| 核验 | 402 | 68 | 1.35 秒 | HTTP 200，stop |
| 合计 | 2,945 | 161 | 6.95 秒 | 2 次完整模型请求 |

Top-5 命中形成 35 个可引用单元。另计 1 个重复项和 65 个预算排除项。用冻结 Top-5、原 tokenizer 和现有 Registry 离线复建，重现 35 个单元及相同的发布引用，并逐项记录 65 次预算排除的块、来源跨度和尝试输入长度。列表记录排除事件，独立物理论文数量另行计算。 [65 项预算排除清单](../local-runs/campaign-v030/evidence-first/final-acceptance/d02_context_budget_exclusions.jsonl)

这是开发诊断集的首次真实端到端发布成功。D02 曾参与调试，独立泛化表现仍待正式评测和人工审核。D04 两次真实误放行继续作为已知验收失败，关系协议复检仍将缺证的控制权论断判为直接支持。 [D04 真实复核](../local-runs/campaign-v030/evidence-first/rechecks/ask_C_5f0327709cb7403c964c708deb8ee1b0_relation.json)

## 冻结题独立性与语料覆盖

冻结基线 SHA-256 与既有覆盖清单一致。20 题均为 verified，16 题标记可答，4 题标记信息不足。按题干归一化核对 D01–D06，完全相同的题干为 0。检查 1,724 个正式块中的题干和参考答案完整字符串，命中为 0，登记引用均来自 PDF 正文。Q08 的综合征主题与部分开发题接近，Q14 的 i.i.d. 假设与 D03 相关，Q16 与 D03 共用论文但评价不同论断。该检查覆盖题干和冻结输入，模型预训练来源和语义级重叠仍无独立证明。

12/20 题的标注来源可按归档版本、论文标题或 DOI 匹配到现有语料。其中可答题 8/16，信息不足题 4/4。剩余 8 题可能有替代证据，具体段落及召回覆盖由人工另判。Q16 暂列第一道新问法。预查 2410.12551v1 第 2 页有随机二元 POVM 与通过效应的正文，完整方法比较及数学条件仍待逐条审查。 [逐题评测计划与覆盖](../local-runs/campaign-v030/evidence-first/final-acceptance/evaluation_plan.json)

## A/B/C 统一审核

| 组别 | 评测对象 |
|---|---|
| A | 同一 Qwen 无检索回答，归档 A 的最终结果和调用统计。 |
| B | 同一 C 档案的 `prediction.candidate`，保留程序绑定的引用，状态 unverified。 |
| C | 同一 C 档案的 `prediction.answer`、引用、拒答原因和核验结果。 |

B 和 C 共用同一次生成及同一个检索上下文。A 与 C 用完全相同的冻结题干。记录每题的实际召回、进入 Registry 的证据、生成及核验请求、Token 和耗时。审核员逐项判题意匹配、科学正确性、必要条件、引用出处、引用支撑与拒答质量。每个引用分别记录可定位性和实际支持，避免把有效编号计成论断受支持。候选为空或检索失败时可记录缺证，生成或核验错误另列。审核表包含 20 题、A/B/C 三组字段及独立审核状态，参考答案、评分点和来源只供审核。正式准确率、引用指标、误拒和误放率保持 pending。 [统一人工审核表](../local-runs/campaign-v030/evidence-first/final-acceptance/manual_review.jsonl)

## 预算及授权后的命令

旧 24 次账本的首次诊断记 5 次 BGE 查询及 14 次成功 Qwen 请求，共 19 次。旧协议后续共有 4 次请求尝试，2 次送达、2 次未送达。旧共同账本累计计入 21/24，剩余 3 次，归属于旧实验。Evidence-First 独立实测档案另记 D02、D04 各 2 次 Qwen，以及关系版各 1 次仅核验，共 6 次。两个 ask 档案各有一组 Dense 检索结果，未分别记录 embedding 是否命中缓存。D02 本次成功占独立档案中的 2 次。关系版两次复核预算已用完。本轮新增请求为 0。正式评测预算等待授权。 [逐阶段预算审计](../local-runs/campaign-v030/evidence-first/final-acceptance/budget_audit.json)

下一轮优先复用冻结的 D03 Dense i.i.d. 候选与证据、D04 设备控制者负例、D05 域外题回执，并另跑 Q16。D04 应区分历史错误主体和此次 E21 上缺证误放行，D05 核对是否仍能拒答。D02 已有真实结果可直接用于回归对照。一个新题完整三组最多用 3 次 Qwen 与 1 次 Dense 查询。全 20 题上限预估为 60 次 Qwen 与 20 次 Dense 查询，审批和执行单独进行。

以下数据检查可以离线执行。

~~~cmd
REM Run from the QResearch-Agent repository root
set "QRPY=python"
"%QRPY%" -X utf8 -B -m evaluation.evaluate --check-only
~~~

下列为 **正式评测预算授权后** 的单题命令。第一条 A，第二条 C。B 读取第二条的候选。后续题按评测计划中的完整题干逐题置换。

~~~cmd
REM Run from the QResearch-Agent repository root
set "QRPY=python"
set "QWENTOK=D:\AI\models\qwen3.5-9b-tokenizer\tokenizer.json"
set "BGE=D:\AI\models\bge-m3-5617a9f"
set "QRQUESTION=直接测量投影 P 与随机选择局域验证测量的主要区别是什么？"
"%QRPY%" -X utf8 -B -m scientific_rag --qwen-tokenizer "%QWENTOK%" ask --layer A "%QRQUESTION%"
"%QRPY%" -X utf8 -B -m scientific_rag --qwen-tokenizer "%QWENTOK%" --bge-root "%BGE%" ask --layer C "%QRQUESTION%"
~~~

将命令输出的两个 artifact 路径填入相同问题的审核行。B 使用 C 档案，复用候选、实际引用登记和召回结果。旧有 V0.1 无检索 Prompt A/B 与这里的评测组各自记账。

## 回归与完整性

179 项全量回归通过。重算 110 个历史保护文件及 4 份 Evidence-First 真实运行档案哈希，冻结核心文件未变化。Qdrant 离线读验 1,724 个 1,024 维向量及 payload 与冻结快照一致，覆盖 37 篇论文及 752 个物理页。1,083 个历史文件保留之前的完整性报告，本次直接重算使用当前保护清单。 [本轮完整性核查](../local-runs/campaign-v030/evidence-first/final-acceptance/integrity_check.json) · [回归日志](../local-runs/campaign-v030/evidence-first/final-acceptance/regression_tests.log)


## Q16 真实 A/B/C 单题预审

用户本机已用同一 Qwen 版本、同一冻结题干执行 A 和 C。B 取自 C 的同一次生成。Q16 询问理想投影 P 与随机局域验证测量的区别。依据冻结评分点和实际引用作离线预审，**Q16 未通过**。独立人工审核仍为 pending。 [A 真实回执](../local-runs/campaign-v030/evidence-first/ask_A_37c839c9abd04e3e9870596f661da2a2.jsonl) · [B/C 共享真实回执](../local-runs/campaign-v030/evidence-first/ask_C_e9efa2e34ecc4667925bc8d5c5d1fcba.jsonl) · [预审明细](../local-runs/campaign-v030/evidence-first/final-acceptance/q16_live_review.json)

| 组别 | 本机结果 | 离线预审 |
|---|---|---|
| A | answer / unverified | 部分切题。识别了直接投影与随机局域取样的区别，但缺少理想通过效应和加权验证算符，也混入状态重构等旁支说明。 |
| B | unverified 候选 | 改答 SOP 与 PLM 的比较，未覆盖 P 的通过效应、随机局域通过效应的加权组合及其实现与统计权衡。 |
| C | answer / model_verified，3/3 论断支持，coverage complete | 原样发布 B 的旁支比较。系统的 complete 裁决与实际题意覆盖不符。 |

Top-5 有一块来自标注论文 2410.12551v1 第 5 页，预查的第 2 页正文块未被召回。48 个引用单元中，38 个来自 2410.15870v4，10 个来自 2410.12551v1。实际发布只引 2410.15870v4 第 6 页的 E35 和 E30。重建引用登记确认两者都可定位。E35 支持该 SOP 使用局部泡利测量，并限定在泡利测量前无各方经典通信。E30 支持 SOP 的 i.i.d. 假设和 PLM 对抗性状态设定。两段均未支持题目要求的投影与随机局域验证比较。失败涉及关键段落召回缺口、候选偏题和 C 覆盖误判。D02 的已验收结果仍单独保留。

| 调用 | 输入 Token | 输出 Token | 模型请求耗时 |
|---|---:|---:|---:|
| A 生成 | 176 | 139 | 5.40 秒 |
| B/C 共享生成 | 2,558 | 145 | 3.27 秒 |
| C 核验 | 553 | 118 | 2.21 秒 |
| 合计 | 3,287 | 402 | 10.87 秒 |

三次请求均为 HTTP 200、stop。Q16 使用一次 Dense 检索。此次整理新增模型请求 0 次。两份原始运行文件及历史保护清单哈希一致。统一审核表已填入 Q16 三组回执，独立人工判分字段保持待填。 [更新后的审核表](../local-runs/campaign-v030/evidence-first/final-acceptance/manual_review.jsonl)

