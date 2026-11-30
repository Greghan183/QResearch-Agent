# 科研文献数据流水线

~~~mermaid
flowchart TD
    A["arXiv 候选 JSONL"] --> B["版本化 SQLite"]
    B --> C["规则分类"]
    C --> D["指定版本 PDF 下载"]
    D --> E["页级解析"]
    E --> F["质量检查"]
    F --> G["结构化语料"]
    F --> H["质量报告与失败记录"]
~~~

## 安装与运行

流水线需要 Python 3.10+、HTTPX 0.28.1、PyMuPDF 1.26.6。SQLite 随 Python 提供。完整版本和回归测试环境见 [V0.2.4 验收报告](V0.2.4_REPORT.md)。已有 V0.1 环境时，可只安装这两个新增依赖。一次实验使用同一目录和同一阈值文件，便于比较。

~~~bat
set "QRESEARCH_PY=python"
"%QRESEARCH_PY%" --version
"%QRESEARCH_PY%" -m pip install httpx==0.28.1 PyMuPDF==1.26.6
"%QRESEARCH_PY%" -m ingestion.pipeline ingest --input "data\corpus\candidates(1).jsonl"
"%QRESEARCH_PY%" -m ingestion.pipeline classify
"%QRESEARCH_PY%" -m ingestion.pipeline download --limit 5 --ids 2410.12551 2408.13687 2112.03708 2109.10805 2410.15870
"%QRESEARCH_PY%" -m ingestion.pipeline parse --limit 5
"%QRESEARCH_PY%" -m ingestion.pipeline export
"%QRESEARCH_PY%" -m ingestion.pipeline stats
"%QRESEARCH_PY%" -m unittest discover -s tests -v
~~~

~~~bat
"%QRESEARCH_PY%" -m ingestion.pipeline run --download-limit 5 --dry-run
"%QRESEARCH_PY%" -m ingestion.pipeline run --download-limit 5
"%QRESEARCH_PY%" -m ingestion.pipeline run --download-limit 5 --cache-only
~~~

- 未给出输入路径时，依次尝试 candidates.jsonl 和 candidates(1).jsonl。显式指定且缺失的 candidates.jsonl 也可回退到同目录的后者。日志显示实际输入路径。
- 下载限额默认 5，上限 20。默认优先选择验收的 5 篇，之后按规则分数和 ID 排序。通过 --ids 指定顺序；超过限额的 ID 不进入该批次。独立 parse 在可用 PDF 中选择，同样支持 --ids。
- --data-dir 可用于隔离实验。自定义路径建议位于项目目录外，或单独配置 Git 忽略。--log-level 支持 ERROR、WARNING、INFO、DEBUG。
- --dry-run 打印计划并校验输入文件路径。--cache-only 验证现有 PDF 缓存。ingest、classify、parse、export、stats 均可离线执行。
- 退出码 0 表示执行完成，1 表示运行错误，2 表示 CLI 参数错误，3 表示存在逐条失败、未尝试、部分解析或质量排除，130 表示用户中断。默认导出覆盖当前最新版本中通过检查的页面。
- 每次实际运行在 SQLite 留下记录，并生成 reports/runs/运行号/。reports/ 下的同名文件显示最近一次运行。网络请求、响应状态和临时错误按尝试记录；失败 JSONL 同时包含历史失败及当前完整性问题。

## 模块接口与恢复行为

| 模块 | 入口 | 行为 |
|---|---|---|
| arxiv_client | collect、parse_feed | 获取 Atom 元数据并生成候选快照 |
| models、repository | PaperMetadata.from_record、Repository.ingest、Repository.versions | 归一化 ID、事务写入、保存主体和历史版本 |
| classifier | Classifier.classify | 输出多标签、短语证据、规则版本、配置指纹与排序分数 |
| downloader | Downloader.fetch、download_papers | HTTPX 流式下载和有界重试，写入 PDF 校验结果 |
| parser | parse_papers、read_pages | PDF 物理页定位、文本块及位置、阅读顺序和质量标记 |
| quality | summarize、write_reports | 当前库统计、每次运行的报告、失败和请求记录 |
| exporter | export_pages | 按 arXiv ID、物理页序写入可追溯 JSONL |
| pipeline | python -m ingestion.pipeline | 串行协调各阶段，保存运行状态 |

类目 quant-ph 只在存在主题命中时加分。默认标签权重可用 --rules-config 覆盖，例如使用 JSON 对象 {"label_weights":{"RELATED":1},"keyword_weights":{"subspace verification":8},"title_multiplier":2}。每个标签取最高短语得分后求和。该分数用于筛选候选，人工仍需检查相关性。低相关性记录保留在库中。

--quality-config 接受包含部分阈值的 JSON 对象。例如 {"sparse_chars":30,"garbled_ratio":0.02,"formula_symbols":12,"formula_ratio":0.04,"min_nonempty_ratio":0.05,"max_garbled_pages_ratio":0.5,"allow_partial":true}。前四项影响页级标记和解析缓存，后三项影响版本级导出。页面存在少量或没有文本时保留页序，空白图表页可带标记进入通过检查的版本。

下载最多一个活动连接，PDF 请求起点相隔至少 15 秒，重定向和重试也计入。仅请求所选 arXiv 版本的 HTTPS PDF 路径，逐跳校验主机、端口与版本。连接超时 12 秒、读取超时 30 秒、最多 3 次尝试、64 MiB 上限。持续 429、403 或超过单次等待上限的 Retry-After 会暂停本批。下次命令读取上次的等待期限。中断后校验已有产物再继续，未完成单个文件从头重试。缓存命中以文件大小、SHA-256 和 PDF 可解析性为准。

原文和解析产物来自论文。arXiv 元数据可按其数据规则使用，全文许可按论文版本判断。许可缺少人工核对的来源时记为 unknown，下载只供本地科研处理。arXiv 对 PDF 自动请求和旧版 API 分别规定访问节奏。

- [arXiv 自动访问说明](https://info.arxiv.org/help/robots.html)
- [arXiv robots.txt](https://arxiv.org/robots.txt)
- [arXiv API 使用条款](https://info.arxiv.org/help/api/tou.html)
- [arXiv 论文许可](https://info.arxiv.org/help/license/index.html)

PyMuPDF 项目采用 AGPL 或商业许可，分发依赖或服务时需核对适用条款。源码交付包包含依赖声明。

- [PyMuPDF 许可](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright)

## 解析边界

章节提示来自可见标题行的规则匹配，并可沿阅读顺序延续到下一页。双栏重排依赖文本块坐标和跨栏区域，图注、多栏嵌套和跨页公式仍需抽查。PDF 中抽取的是字形文本与布局，公式保真和 LaTeX 源码还原有局限。扫描页暂时标记，后续人工检查或单独评估 OCR。
