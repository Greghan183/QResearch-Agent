# Data-3.0 论文增量与 QA 试生产

## 论文、解析与索引

从既有目录按标题和摘要用途、版本、明示许可及重复情况选择 50/50 篇，来源为 49 个 CC BY 4.0 和 1 个 CC BY 3.0 精确版本。在初次元数据检查中没有读取版本 PDF 链接，补正后按同样准入条件完成筛选，首批已下载文件由现有缓存机制复用。失败记录随批次保留。
实得 **50 份有效 PDF、50 篇完成解析、50 篇可检索**。下载结果 success 50，解析状态 SUCCEEDED 50。共入独立 Qdrant 集合 1384 个正文 Chunk。合计技术入库 150 篇，距 500 篇还差 350 篇。按本批采用的保守 CC BY/CC0 来源记录口径，累计 105 篇，距 500 篇还差 395 篇。
CPU 解析共见 1203 个物理页，准入 1095 页，1095 条保留页坐标。原始提取得到 340 个含待审公式记录的页，已确认公式 0。显式表格块覆盖 0 页，仅反映解析器标注，不代表完整表格恢复。数学风险 Chunk 单独隔离。现有 Data-2.2 按 100 篇及 3,276 个 Chunk 保存。
增量检索索引校验点数 1384，独立向量编码 1384 条，装配和建索引检查约 89.7 秒。
[下载和解析账本](../local-runs/data30-execution/corpus-delta/run_metrics.json) · [版本清单](../local-runs/data30-execution/data_version.json) · [索引核验](../local-runs/data30-execution/index-delta/index_verification.json)

## QA 试生产

共 10 条候选，一次生成对应一条候选，自动准入 **0**，新增 Gold **0**，新增独立评估数据 **0**。全部 10 条来源通过来源引用回定位。按问答文本规范化的精确去重口径，重复 0 条。语义去重和科学审核仍需独立抽查。

| 阶段 | 请求 | 输入 tokens | 输出 tokens | 推理用时秒 |
| --- | ---: | ---: | ---: | ---: |
| draft | 10 | 3,254 | 668 | 16.26 |
| screen | 6 | 2,799 | 379 | 9.76 |

批次墙钟时间 26.59 秒。按十条计算约 1354 候选/小时，实测有效 QA 产量 **0 条/小时**。最大预算 20 次，实际 16 次，因候选前置门禁省下 4 次。错误标签可以重叠，CLAIM_UNSUPPORTED 5，CONDITIONS_UNCONFIRMED 6，UNVERIFIED_MATH 2，answer_numeric_or_unit 1，claim_numeric_or_unit 1，unverified_math 1。
六次核验的条件票均为 uncertain。其余候选存在数学来源或数字不匹配等前置问题。原文描述经典线性码却生成“量子线性码”的样例应重点核查科学对象。关于筛选、测量结果与物理过程的区别列为独立审核项。
当前无法由零自动准入估算完成 5,000 条所需的候选、请求或耗时。应先独立审阅这十条，分开处理生成科学对象错误、必要条件和核验误拒，再决定是否扩大批量。既有 83 条不同问答、15 个严格自动准入任务修订和 13 条人工 Gold 保持各自口径。
[独立审核页](../local-runs/data30-execution/qa-pilot/independent_review.html) · [逐条来源和状态](../local-runs/data30-execution/qa-pilot/pilot_summary.json) · [独立请求账本](../local-runs/data30-execution/qa-pilot/request_ledger.json)
