# Data-3.0 第二阶段语料扩建报告

从既有 QEC/QSV 排名目录筛选 100/100 个不同作品，均核到精确版本 CC BY 4.0。本批新增元数据 HTTP 查询 277 次，使用历史版本许可回执减少重复查询。过滤已入库的无版本 arXiv ID、标题、DOI，并在下载后校验 PDF 哈希。实际有效 PDF **100**，成功解析 **100**，最终可检索 **100** 篇，其中合格开放许可 **100** 篇。选中与入库各有单独分母。
下载任务 SUCCEEDED 100。下载错误 0。解析任务 SUCCEEDED 100，解析错误 0。数学隔离 Chunk unverified_math_risk 2218。许可检查、下载和 CPU 解析共 1886.2 秒，CUDA 独立新增编码 2979 条，索引流程 262.3 秒。旧集合均保留。
[筛选及许可](../local-runs/data30-wave2/corpus-delta/selection.json) · [下载与解析回执](../local-runs/data30-wave2/corpus-delta/run_metrics.json) · [索引复核](../local-runs/data30-wave2/index-delta/index_verification.json)

| 范围 | 独立入库作品 | 精确版本 | Chunk | 物理页 | 准入页 | 坐标页 | 公式风险页 | 已审核公式 | 有显式表格块页 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Data-2.2 | 100 | 100 | 3,276 | 2,291 | 2,134 | 2,134 | 652 | 0 | 0 |
| Data-3.0 第一批 | 50 | 50 | 1,384 | 1,203 | 1,095 | 1,095 | 340 | 0 | 0 |
| Data-3.0 第二批 | 100 | 100 | 2,982 | 2,693 | 2,522 | 2,522 | 839 | 0 | 0 |
| 累计 | 250 | 250 | 7,642 | 6,187 | 5,751 | 5,751 | 1,831 | 0 | 0 |

公式风险按解析记录统计，含待确认公式或风险页。表格按实际 `block_type` 统计，完整表格恢复率未经人工标注验证。第二批有 171 页留在解析待复核队列。PyMuPDF 记录少量色彩空间告警，100 篇均有可解析并准入的正文。每篇的解析状态、源文件哈希及页码另有明细。

## 历史 45 篇许可复核

已读取 45 个精确版本的公开许可记录，其中 **14 篇**原标未知，现确认 CC BY 4.0。另有 2 篇 CC BY-SA、4 篇 CC BY-NC-SA、3 篇 CC BY-NC-ND、18 篇 arXiv 非独占发布许可和 4 篇历史假定非独占发布许可。该 45 篇原有索引和历史许可记录保持原样。保守统计按 CC BY/CC0，沿用旧口径累计 **205**，计入新取得的精确版本许可后为 **219**。
CC BY 仍需遵守署名和许可告知。SA、NC、ND 的具体共享限制按原许可记录。arXiv 非独占许可覆盖平台发布，仅凭该许可不能确定独立下游再分发权限。 [逐版本许可账本](../local-runs/data30-wave2/legacy_license_results.json) · [arXiv 许可](https://info.arxiv.org/help/license/index.html) · [历史假定许可](https://arxiv.org/licenses/assumed-1991-2003/license.html) · [CC BY](https://creativecommons.org/licenses/by/4.0/) · [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/) · [CC BY-NC-SA](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [CC BY-NC-ND](https://creativecommons.org/licenses/by-nc-nd/4.0/)

## 27B 协调与预算

上一轮独立 M1–M3 项目状态为 `waiting_for_authorized_official_pull_and_data_index`，实际账本已记 0 次。此前资源预检为 16,311 MiB 显存、约 31.7 GiB RAM、约 676 GB D 盘空闲。主权重与资源状态继续由上一轮独立进程记录。第二阶段未调用科研模型，也未发出 QA 生成或核验请求，数据请求累计仍为 16 次。 [原模型进度](../local-runs/data30-execution/model_provision.json) · [本轮本机资源抽查](../local-runs/data30-wave2/model_coordination.json) · [模型预检](MODEL_CAPABILITY_COMPARISON_REPORT.md)

定向离线回归 41 项通过，复核了 10 个历史审核页面对应关系与 12 个候选来源定位。 [离线回归日志](../local-runs/data30-wave2/regression_wave02.log) · [QA 审核材料核对](../local-runs/data30-wave2/qa_artifact_validation.json)

[累计数据及规则](../local-runs/data30-wave2/corpus_wave02_summary.json) · [历史保护校验](../local-runs/data30-wave2/integrity_after.json)
