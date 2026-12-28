# QResearch-Agent

量子计算领域的科研问答与辅助系统，面向课程方向 01-NLP，重点覆盖量子纠错（QEC）与量子子空间验证（QSV）。V0.1 的基础问答与无检索评估入口仍可使用。V0.2 支持版本化文献、PDF 语料、快照、证据质量检查与科研 QA 审核。

## 第三次进度 · V0.6.1

开放许可子集已达到 **500 篇论文、14,332 个 Chunk**。系统支持多来源向量联合检索、精确版本过滤、CUDA 重排序和有证据引用的科研问答。第三轮 QA 产生 30 条候选，14 条通过程序初筛。独立复核仍需确认科学质量与引用，累计新增正式 Gold 为 0。

[第三次进度报告](docs/PROGRESS_REPORT_03.md) · [实验与回归结果](evidence/v061/README.md) · [科研问答入口](experiments/README.md) · [路线图](ROADMAP.md)

[第五次阶段进展（progress-05）](docs/PROGRESS_REPORT_05.md) · V0.6.0 开发实验、P‑Raw 配对评价与 Web 更新。

### P‑Raw 实验与 Web 更新

- 可选 P‑Raw 支持原句级证据绑定、可追溯相邻跨度、双论文独立核验与按题意发布。P0/V0 继续作为默认配置。
- Web 界面采用楷体及 Times New Roman，加入知识库统计、问题示例、可定位的参考文献卡片、中文核验状态和自适应窄屏布局。
- 独立论文检索页直接查询文献目录，精确 arXiv 版本不会被误识别为问答任务。
- C08 的两条论断经一次真实 V0 核验获得支持，修复后用同一回执离线回放得到 `answer`，保留原有三处引用。详情和仍有限制的案例见 [P‑Raw 与 Web 更新记录](docs/P_RAW_WEB_UPDATE.md)。

## 历史里程碑 V0.3.0

本地 Evidence-First RAG 已完成工程基线及 20 题 A/B/C 正式运行。QEC/QSV 语料包含 37 篇论文，索引覆盖 752 个物理页和 1,724 个 1,024 维向量。179 项回归通过。

20 题中 A 给出 12 条回答，B 产生 17 条非空候选，C 发布 8 条。独立人工科研正确性、引用支持性和拒答质量仍待审核。D02 的 MWPM 回答提供了真实引用案例，D04 与 Q16 分别保留引用支持和题意覆盖的失败记录。

[最终报告](docs/V0.3.0_REPORT.md) · [阶段进度](docs/V0.3.0_PROGRESS.md) · [评测方式](docs/EVIDENCE_FIRST_EVALUATION.md) · [路线图](ROADMAP.md)

## V0.2.9.1 数据与质量基线

- 文献语料包含 887 条候选论文元数据、37 篇真实全文、916 个原始物理页和 842 个准入正文页。
- QA 试点有 100 条问答和 100 条人工审核决定。V0.2.9 自动准入 44 条，其中 39 条修订稿仍待人工重新确认。
- V0.2.9 完成 30 组 A/B 对照。V0.2.9.1 加入统一证据准入门禁、论断级证据核验和条件感知风险检查。
- 本地使用 Ollama qwen3.5:9b Q4_K_M。在 6 条同候选、同证据槽位的验证任务中，输出 token 减少 84.3%。该结果来自有限开发回归。
- 带本地归档数据的回归为 133／133 通过。500 篇全文及 5,000 条专业 QA 仍是待质量验收的并行目标。

[阶段验收报告](docs/V0.2.9.1_REPORT.md) · [公开实验汇总](evidence/v0291/README.md) · [路线图](ROADMAP.md) · [第二次进度报告](docs/V0.2.9.1_PROGRESS.md)

## 安装及运行

语料入口及测试在指定的 LangChain Python 3.12 环境验收。以下为保留的 V0.1 问答说明。包内的 `config.py` 通过环境变量读取模型设置，已有用户配置应作为独立文件保留。

```bat
conda activate langchaind1env
python --version
python -m pip show langchain langchain-openai python-dotenv
python -m pip check
```

若依赖缺失或版本不兼容，再执行 `python -m pip install -r requirements.txt`。依赖范围是预期兼容范围，实际运行通过后记录精确版本。`.env.example` 是公开模板，实际配置只保存在本地 `.env`。此前分享过的密钥应撤销并换新。模型名示例 `deepseek-chat` 以服务商当前支持为准。

```bat
python config.py
python main.py
```

默认流式输出。输入 `/sync` 切换同步、`/stream` 切回流式、`/clear` 清空历史、`/exit` 退出。仅保留最近 6 轮完整问答，失败回答不进入历史。该入口使用 V0.1 的无检索问答。V0.3.0 的本地 RAG 与评测入口见上方评测方式。

## 测试和基线评估

在项目根目录执行：

```bat
python -m unittest discover -s tests -v
python -m evaluation.evaluate --smoke --check-only
python -m evaluation.evaluate --smoke
```

第一条不使用真实 API；第二条只检查调试数据；第三条发起两个真实 API 请求。先测试 CLI 再运行调试实验。正式评测使用本地独立的 20 道已核验题和标准答案。持有评测档案时可将其放在 data/baseline_qa.json。该文件保存在本地。

```bat
python -m evaluation.evaluate --check-only
python -m evaluation.evaluate
```

默认正式实验发起 40 次请求（A/B 各 20 次）；服务商可能收费。固定数据集、参数、Prompt，每次使用独立会话。结果保存在 `results/v0.1/<run_id>/`。人工填写 `annotations.jsonl`：`correct`、`over_refusal` 用于可回答题，`appropriate_abstention` 用于不可确定题；两类均填写 `unsupported_or_false`、`unverifiable`（布尔值），可回答题填写 `covered_points`（命中关键点数，整数）。其余不适用项保留 null。无法核实不能自动算作错误。完成后：

```bat
python -m evaluation.score results/v0.1/实际运行目录名
```

## 项目进度

详见 [路线图](ROADMAP.md) 和 [Windows 安装与复跑](INSTALL_WINDOWS.md)。基础 RAG 和真实文献引用已实现，5,000 条领域数据仍待质量验收。生成的代码和题目须由本人检查、真实运行及评分；不得把初稿和模拟测试当作正式实验。课程提交路径 `LLM-Course-Assignments-2026/01-NLP/submissions/学号-姓名-01-NLP.md`；报告需包含真实项目链接、实际提交版本和实验结果。


## V0.2.4 科研文献数据流水线

接入 V0.2.1 的 arXiv 候选快照，依次导入 SQLite、规则分类、下载指定版本 PDF、结构化解析并导出页级语料。文献流水线使用 Python 3.10+，只需新增 HTTPX 与 PyMuPDF。候选正文、元数据和评测档案保存在本地。已有候选文件可以命名为 candidates.jsonl 或 candidates(1).jsonl。

在 Windows CMD 中，于项目根目录使用现有 Conda Python。

~~~bat
"python" --version
"python" -m pip install httpx==0.28.1 PyMuPDF==1.26.6
"python" -m ingestion.pipeline run --download-limit 5 --dry-run
"python" -m ingestion.pipeline run --download-limit 5
"python" -m unittest discover -s tests -v
~~~

运行记录与质量报告保存在 data/corpus/reports/。上面的 run 只在下载阶段访问 arXiv。添加 --cache-only 可从本地有效 PDF 继续。原始 PDF、解析全文、语料导出和数据库应留在本地。

详见 [数据流水线](docs/DATA_PIPELINE.md)、[数据结构](docs/DATA_SCHEMA.md)及 [V0.2.4 验收报告](docs/V0.2.4_REPORT.md)。


## V0.2.6 PDF 语料与证据准入

在现有 PDF 与 V0.2.5 已验证解析结果上构建 V2，支持 exploratory、standard 和 strict_scientific。公式候选及跨解析器关联进入人工复核队列，正式公式集接收实际审核决定。详见 [数据结构与运行方式](docs/CORPUS_V2_SCHEMA.md) 与 [实测报告](docs/V0.2.6_REPORT.md)。
