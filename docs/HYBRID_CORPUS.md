# V0.2.7 混合语料使用

| 来源 | 路径与验收状态 |
|---|---|
| A 精确 PDF | 版本化下载器和 PDF 缓存接口可用。历史 Linux 基准曾包含 5 个原始 PDF，本机尚未找回这组文件。20 篇为试点上限。 |
| B 开放正文 | 选用 OpenAlex TEI 作为待验证的结构化来源。OpenAlex 论文记录的开放获取位置用于发现；其直接 PDF/TEI 内容独立计量并需 API Key。APS 论文页确认 QSV 题名、DOI 与期刊副本的 CC BY 4.0。精确预印本与出版副本的页码对应尚未确认。外部正文下载未获批准，实际入库 0 条。 |
| C 元数据和摘要 | 审计留存的 887 篇 arXiv 记录后作为书目和摘要导入，每条能回链。审计没有重复采集这些元数据。 |

[arXiv 论文页](https://arxiv.org/abs/2410.12551) · [APS 出版与许可](https://journals.aps.org/prxquantum/abstract/10.1103/fyw6-lq1l) · [OpenAlex 内容](https://help.openalex.org/access/fulltext/) · [OpenAlex 认证](https://help.openalex.org/api/authentication/)

## Windows CMD

从独立解包目录运行。完整 PDF 模式以现有原始 SQLite 和五份精确版本 PDF 为输入。只有候选导出时，按安装说明运行 `--metadata-only`。 [Windows 安装步骤](../INSTALL_WINDOWS.md)

```bat
set "QRPY=python"
set "QRINPUT=%CD%\metadata\candidates.v027.audit.jsonl"
"%QRPY%" -m ingestion.scale_pipeline check --root data\corpus\campaign-v027
"%QRPY%" -m unittest discover -s tests -v
"%QRPY%" -m ingestion.scale_pipeline audit --baseline data\corpus --input "%QRINPUT%"
"%QRPY%" -m ingestion.scale_pipeline plan --baseline data\corpus --input "%QRINPUT%" --target-papers 20
"%QRPY%" -m ingestion.scale_pipeline run --baseline data\corpus --root data\corpus\campaign-v027 --input "%QRINPUT%" --target-papers 20 --offline --parser-cache data\corpus
"%QRPY%" -m ingestion.scale_pipeline resume --baseline data\corpus --root data\corpus\campaign-v027 --offline
"%QRPY%" -m ingestion.scale_pipeline status --root data\corpus\campaign-v027
"%QRPY%" -m ingestion.scale_pipeline snapshot --root data\corpus\campaign-v027 --profile strict_scientific --snapshot strict_pilot
```

`check` 和 `plan` 不下载或初始化语料。运行后复制返回的快照路径到 `verify --snapshot`。有数据缺口时使用 `add-paper <arXiv ID、DOI、work_id 或审核 JSON>`，先加 `--dry-run`。未识别的 DOI/ID 需要先取得并导入可信元数据。本地只有书目时会记录 unavailable。

`import-external --input <已批准文件> --authorized` 不联网。每批最多 50 MB，每个试点最多 50 条。字段包括 provider、release_id、upstream_id、source_kind、evidence_scope、title、text、source_url、source_license、dataset_license、license_url、approval_reference，以及可用的 section_path、char_start、char_end、offset_coordinate_system。片段来源文档未知精确版本时不填写版本、页码或 bbox。OpenAlex 公共 API 发现探针未取得响应，本次实测的外部元数据位置通过 APS 和 arXiv 官方页面查到。全文获取与源端传输预算仍待真实授权和联网验收。 [离线适配器](../ingestion/external_source.py)
