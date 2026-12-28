# QResearch-Agent 第五次项目进度报告

**课程方向** 01-NLP　｜　**日期** 2026-12-27　｜　**分支** progress-05

本次集中记录 V0.6.0 证据引导问答实验、P-Raw 配对评价及其最小修复、Web 工作区更新。当前冻结基线为 500 篇开放许可论文、14,332 个正文 Chunk、Qwen3.5:9B、P0/V0 默认配置。

本次源码更新已包含在 GitHub 的两个真实提交中：[8f8d952（V0.6.0 模块）](https://github.com/Greghan183/QResearch-Agent/commit/8f8d952d1fbe038f8cd8628299d7bb96655ca808)、[c4e52be（P-Raw 与 Web）](https://github.com/Greghan183/QResearch-Agent/commit/c4e52beb46a64cb132834d72552b0fb134a12fba)。本次进度分支基于后者。远程未发现名为 progress-04 的分支或标签，故以下按可核对的源码提交与对应阶段实验记录确定范围。

## 一、V0.6.0 可选科研问答模块

参考 PaperQA2、OpenScholar、Open Deep Research 和 STORM 的问题规划、证据提取及多来源分析思路，新增以下独立实验模块，继续复用原有检索与 V0 科学核验。

| 代码 | 本次实现 |
| --- | --- |
| `scientific_rag/question_planner.py` | 从原始题面识别问题类型、研究对象、必要条件及比较维度 |
| `scientific_rag/evidence_extractor.py` | 可选提取式证据装配，保留原文及来源坐标 |
| `scientific_rag/comparison_planner.py` | 双论文按精确版本分别检索，避免跨论文证据混绑 |
| `scientific_rag/answer_generator_v060.py` | 结构化回答、证据槽与输出预算 |
| `scientific_rag/answer_repair.py` | 可选一次受限修复，修复后重新核验 |
| `scientific_rag/candidate_v510.py`、`delivery_v059.py` | 保存可选候选与交付实验路径 |
| `evidence_first.py`、`comparison.py`、`research_agent.py`、`router.py`、`verification.py` | 接入可选路径，复用现有默认工作流 |

在 20 道开发题上完成离线装配。两道真实开发题共发出 14 次本机模型请求，均返回 HTTP 200 并正常结束，消耗 41,412 输入 Token、1,862 输出 Token，模型客户端累计 49.69 秒。一题出现术语错误放行，另一道双论文题受结构错误阻断，一次受限修复后仍失败。45 项离线测试及 24 个子测试通过。

现有结果尚不足以替换 P0 默认装配。详见 [V0.6.0 开发快照](V060_EVIDENCE_GUIDED_QA.md)。

## 二、证据装配损失诊断

对 20 道冻结开发题的 22 个参考原文跨度开展离线复盘。重排 Top-5 Chunk 命中 21/22。原口径下 P0 与 V0.6.0 均有 14/22 命中；检查 PDF 断词、原文坐标及实际序列化 Prompt 后，另行计算完整跨度覆盖。每个方案使用相同冻结候选、Tokenizer 和 8,192 Token 上下文预算。

| 装配策略 | 原口径入册 | 实际 Prompt 完整跨度 | 单槽完整必要限定语 | 正文 Prompt Token |
| --- | ---: | ---: | ---: | ---: |
| P0 | 14/22 | 20/22 | 10/16 | 95,224 |
| V0.6.0 提取式 | 14/22 | 20/22 | 10/16 | 95,265 |
| P-Raw | 15/22 | 21/22 | 15/16 | 53,590 |
| P-Raw-Neighbor | 15/22 | 21/22 | 15/16 | 54,714 |

P-Raw 直接保留原始 Chunk，减少证据槽及序列化开销，正文 Prompt Token 较 P0 减少 43.7%。P-Raw-Neighbor 的额外相邻扩展未进一步提高本批完整跨度覆盖。DEV060-20 的两处实际缺口来自证据槽预算拒绝与重排 Top-5 切断。装配对照没有新增模型请求、向量编码或重排打分。

## 三、12 题模型能力与 P-Raw 真实配对实验

冻结 12 道开发题，使用相同本机 Qwen3.5:9B 对照三种证据条件。M1 为原 P0，M2 为 P-Raw，M3 为理想 Oracle 原文。共完成 36 个计划单元及 58 次真实模型请求，无自动重试。候选与最终交付分别生成独立匿名审核包；审核结果各覆盖 36 个匿名 ID，在锁分及哈希核验后按题号与组别映射配对。审阅来源为独立 AI。

| 实际独立 AI 评价指标 | M1 P0 | M2 P-Raw | M3 Oracle |
| --- | ---: | ---: | ---: |
| 候选完全正确 / 全部计划题 | 3/12 | 8/12 | 8/12 |
| 候选条件完整 / 全部计划题 | 3/12 | 6/12 | 7/12 |
| 候选引用直接支持 | 11/48（22.9%） | 24/40（60.0%） | 16/19（84.2%） |
| 实际交付回答 / 全部计划题 | 3/12 | 4/12 | 3/12 |
| 最终完全正确 / 全部计划题 | 1/12 | 1/12 | 2/12 |
| 最终条件完整 / 全部计划题 | 0/12 | 1/12 | 2/12 |
| 最终引用直接支持 | 3/7（42.9%） | 2/7（28.6%） | 3/3（100%） |
| 生成与核验输入 Token | 64,933 | 48,577 | 9,790 |
| 模型请求累计耗时（秒） | 157.64 | 72.72 | 35.62 |

P-Raw 比 P0 多获得 5 道完全正确候选，输入 Token（含核验）减少 25.2%，最终完全正确交付仍为 1/12。引用支持率的分母为该阶段实际引用数量。Oracle 仅用于诊断；M3 最终三个引用均直接支持，样本量有限。

四组 100 题历史实验的 400 个工程单元及最终交付 AI 审核已锁定，现有档案仍缺少对应的 400 条候选独立评分。因此保留停在揭盲前的状态，无按组科学正确率及语义引用 F1 新结论。

## 四、P-Raw 最小修复与验收

根据真实盲审与回执发现的错绑、条件损失及协议阻断，新增 `scientific_rag/p_raw.py`。生成使用原始证据块，V0 核验缩至支持同一科学对象的原句或相邻连续跨度；双论文先核对两侧证据，区分逐篇说明和横向比较。

对 C02、C06、C08、C09 开展一次最小真实验收，实际发出 3 次生成及 1 次核验。随后仅对 C08 再执行 1 次真实核验，其他改动均通过归档回执离线回归。

| 案例 | 实际结果与仍待解决问题 |
| --- | --- |
| C02 | 原循环群码距错绑保持拦截；允许同一对象相邻原句联合。最新候选将间接论证扩大为必然性，仍未发布。 |
| C06 | 扩展完整公式跨度后，离线回放不再出现数值不一致；公式尚未核验，`UNVERIFIED_MATH` 继续拦截。 |
| C08 | A/B 两侧分别获得 E106 与 E117/E118 支持，2 条论断均为 direct、entailed、complete。真实 V0 原交付 partial，同一真实回执修复后离线交付 answer，保留 3 条引用。真正要求比较但缺少核验链接的对照仍为 partial。 |
| C09 | 第二篇论文需要的模拟工具证据没有召回，生成前以 comparison_evidence_incomplete 拦截。 |

C08 单次真实核验消耗 982 输入 Token、85 输出 Token、5.44 秒。修复后回放保持原核验票、回答及引用，没有新增真实请求。P-Raw 保留为可选实验路径，P0/V0 继续作为日常默认配置。现有小规模开发结果不能支持替换默认路径。

[详细更新说明](P_RAW_WEB_UPDATE.md)。

## 五、Web 工作区优化

- `web_demo/app.py`、`web_demo/styles.css` 与 `.streamlit/config.toml` 完成楷体及绿色主题、响应式布局、知识库统计、示例问题与状态展示优化。
- `web_demo/backend.py` 及界面入口支持目录直接检索、精确 arXiv 版本查找；论文检索不需要调用生成模型。
- 科研回答展示可定位论文引用、PDF 物理页、原文及核验状态；双论文比较可分别检查两侧证据。
- 对 `invalid_candidate_claim` 等结构化候选错误显示中文说明和已检索证据入口，保留实际错误码及科学发布门禁。

本机 Demo [http://127.0.0.1:8512/](http://127.0.0.1:8512/) 已通过 HTTP 200 健康检查。具备本地语料和模型的环境可按 [Web 与实验启动说明](../experiments/README.md) 使用。

## 六、代码回归与本轮结论

最新发布前 68 项定向离线测试与 10 个子测试通过，涵盖 P-Raw、科学问答、双论文比较、会话及 Web。新增了 `tests/test_p_raw.py`、`tests/replay_p_raw_archive.py` 和 `tests/replay_p_raw_live_receipts.py`，扩展 `tests/test_web_demo.py`；可复现冻结回执和本轮交付行为。

```powershell
python -m pytest -q tests/test_p_raw.py tests/test_v060_scientific_qa.py tests/test_web_demo.py tests/test_structured_comparison.py tests/test_research_session.py
```

本轮保留 Open500 原索引、冻结评测和原模型配置。P-Raw 提高候选正确率与装配效率，但未提高本批最终完全正确率；后续若扩大使用，应先以独立持出题验证引用支持与正确交付，继续核查数学风险、双论文缺证和语义误拒。四组探索性实验尚待候选审核补齐。当前未执行 E100、M4/M5 或新模型训练。

**原始归档依据**

| 本轮记录 | 本地冻结档案 |
| --- | --- |
| V0.6.0 开发实验 | `v060-evidence-guided/DEVELOPMENT_ABLATION_RESULTS.md` |
| 装配损失与选择 | `v060-final-diagnostic/PROMPT_EVIDENCE_COVERAGE.md`、`FINAL_OPTIMIZATION_DECISION.md` |
| M1–M3 实验与盲审 | `v060-model-ceiling-m1-m3/RUN_SUMMARY.json`、`blind-review/M1_M3_BLIND_REVIEW_REPORT.md` |
| P-Raw 最小修复 | `v060-praw-final-archive/FINAL_ADOPTION.md`、`offline_replay.json`、`P_RAW_FINAL_AUDIT.zip` |
| 四组审核状态 | `v060-four-group-analysis/MISSING_REVIEW_MATERIALS.md` |
| Web 验收 | `v060-web-ui-refresh/browser-results.json` |

上述路径相对于本机 local-runs。按既有归档规则保留原始回执、冻结题与论文全文，进度分支提交阶段说明及已经发布的代码。此次文档归档不新增模型请求。
