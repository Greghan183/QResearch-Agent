# QuantumCorpus-500 语料建设报告

保守开放许可目标实际 **500/500**，较 219 篇起点新增 **281** 篇，余 **0** 篇。技术入库 **531** 个独立作品及版本，全部集合实际 **15,601** 个可检索正文 Chunk。
优先使用既有目录。补充工作通过 arXiv 官方 Atom 查询开展，精确版本许可逐篇对照，第三批 PDF 请求间隔为 15 秒，第四、五批采用单连接每篇至少 5 秒，位于官方建议范围内。按无版本 ID、标题、DOI 和 PDF SHA-256 去重。 [官方 API 约定](https://info.arxiv.org/help/api/tou.html) · [新候选发现回执](../local-runs/quantumcorpus-500/discovery/discovery_receipt.json)

| 批 | 目标 | 选中 | PDF 成功 | 解析成功 | 可检索 | 新增开放 | 采集和解析秒 | 失败与隔离 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 3 | 100 | 100 | 100 | 100 | 100 | 100 | 2116.2 | 下载 0，解析 0，公式风险隔离 1382 |
| 4 | 100 | 100 | 100 | 100 | 100 | 100 | 1076.8 | 下载 0，解析 0，公式风险隔离 1810 |
| 5 | 81 | 81 | 80 | 80 | 80 | 80 | 781.3 | 下载 RemoteProtocolError 1，解析 DependencyFailed 1，公式风险隔离 1187 |
| 5（原文重试） | 1 | 1 | 0 | 0 | 0 | 0 | 5.9 | 下载 RemoteProtocolError 1，解析 DependencyFailed 1，公式风险隔离 0 |
| 5（替补） | 1 | 1 | 1 | 1 | 1 | 1 | 7.7 | 下载 0，解析 0，公式风险隔离 6 |

| 集合 | 技术入库 | 保守开放 | 点数 | PDF 物理页 | 准入页 | 公式风险页 | 独立隔离 Chunk | 表格块页 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Data-2.2 | 100 | 69 | 3,276 | 2,291 | 2,134 | 652 | 51 | 0 |
| Wave 1 | 50 | 50 | 1,384 | 1,203 | 1,095 | 340 | 815 | 0 |
| Wave 2 | 100 | 100 | 2,982 | 2,693 | 2,522 | 839 | 2,218 | 0 |
| Wave 3 | 100 | 100 | 2,633 | 2,037 | 1,922 | 500 | 1,382 | 0 |
| Wave 4 | 100 | 100 | 2,892 | 2,621 | 2,489 | 736 | 1,810 | 0 |
| Wave 5 | 80 | 80 | 2,393 | 1,928 | 1,823 | 482 | 1,187 | 0 |
| Wave 7 | 1 | 1 | 41 | 25 | 24 | 2 | 6 | 0 |
| 合计 | 531 | 500 | 15,601 | 12,798 | 12,009 | 3,551 | 7,469 | 0 |

保守开放口径主题分布为 bosonic 1、decoder 2、decoding 45、fault_tolerance 37、fidelity 4、measurement 2、qec_experiment 71、qldpc 101、qsv 3、stabilizer 97、state_verification 45、surface 92。题目、作者及完整精确来源另有清单。
原始库及历史回执共 **1500** 个对象核查一致。新增 QA 请求为 0 次，历史 QA 生产请求累计 16 次。
[库清单和主题分布](../local-runs/quantumcorpus-500/corpus500_inventory.json) · [历史保护回执](../local-runs/quantumcorpus-500/integrity_after.json) · [QA 资产和公共补充路线](../local-runs/quantumcorpus-500/QA_ASSET_AND_PUBLIC_DATA_ROUTE.md)

## 27B 模型协调

上一轮独立实验状态为 `waiting_for_authorized_official_pull_and_data_index`，请求账本已记录 0 次。模型活动与数据 GPU 编码分开。
第四批首次启动遇到导入错误，修正后沿用已验收的第三批。第五批原候选 2508.08246v2 的传输重试同样失败，原始失败与补录凭据均归档。
官方权重仍未登记为本机已安装模型。本轮仅检查状态，沿用上一轮授权与冻结入口。
[实际状态](../local-runs/data30-execution/model_provision.json) · [既有资源预检](MODEL_CAPABILITY_COMPARISON_REPORT.md)
