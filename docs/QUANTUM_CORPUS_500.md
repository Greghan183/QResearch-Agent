# QuantumCorpus-500

500 篇按独立作品计数。11 个主题的目标分别为稳定子与 QEC 基础 70、表面码 60、量子 LDPC 50、解码 50、容错 50、QEC 实验 40、QSV 30、量子态验证 50、保真度 30、玻色编码 30、经典影子与量子测量 40。每个作品计入一个主要配额，其他标签照常保留。

QSV 直接研究、QEC–QSV 交叉、量子态验证与邻近研究分别记录。配额缺口保留。选择清单标注 A 类核心理论、B 类主要研究和 C 类背景。当前入口使用精确版本 PDF。外部片段保留原证据类型，开放结构化全文需另做整体版本、许可和覆盖验收。

全文自动准入同时核对作品与版本、实际 PDF 哈希、全部物理页、至少两页且至少 65% 可用正文，并检查正文覆盖跨度。未知再分发许可的 PDF 和引文保留在本机。低风险页采用 PyMuPDF。增强预算及 GPU 资源由现有 Scheduler 控制。高风险数学进入审核队列。

在 Windows CMD 恢复本次扩展。已保存的版本清单和原始文件会被复用。

~~~bat
set "QPY=python"
set "PYTHONUTF8=1"
set "PILOT=%CD%\local-runs\campaign-v027-20"
set "PILOTSNAP=%PILOT%\snapshots\corpus-pilot\5cd996f54d1a7984cbacb98968e44877a69ab452a3f276bfe15caacf7439b7c8"
set "B1=%CD%\local-runs\campaign-v028\b1"
"%QPY%" -B -m ingestion.scale_pipeline resume --root "%B1%" --baseline "%PILOT%" --seed-snapshot "%PILOTSNAP%" --previous "%PILOTSNAP%" --target-papers 100 --corpus-tier 100 --online --max-downloads 86 --traffic-gib 4 --parser-device auto
~~~

300 和 500 篇分别显式设置对应 corpus-tier 和新的独立目录。把前一批实际通过的路径传给 baseline、seed-snapshot 和 previous。用 ingestion.campaign_quality select 产出对应规模的 selection。真实人工验收决定包含 snapshot_id、quality_sha256、decision 和 reviewer，供 previous-quality 校验。

来源规则按 [arXiv API 条款](https://info.arxiv.org/help/api/tou.html) 和 [批量使用说明](https://info.arxiv.org/help/bulk_data.html) 核查。

## 跳过已确认失败的版本并继续第 1 批

预检已通过的替换清单保留现有 37 篇并排除 2610.05222v1。网络恢复后可使用如下 CMD 命令加载新清单。实际运行会复用已经登记的有效 PDF 与解析文件。

~~~bat
set "B1SNAP=%B1%\snapshots\v028-partial-37\83140abcbbbb10da7a07422bcf031435ed280f3cd688968aad15a51983d98e3e"
set "NEWSEL=%CD%\local-runs\campaign-v028\b1-reselection\corpus_selection.jsonl"
"%QPY%" -B -m ingestion.scale_pipeline run --root "%B1%" --baseline "%PILOT%" --seed-snapshot "%PILOTSNAP%" --previous "%B1SNAP%" --selection "%NEWSEL%" --target-papers 100 --corpus-tier 100 --online --max-downloads 86 --traffic-gib 4 --parser-device auto
~~~
