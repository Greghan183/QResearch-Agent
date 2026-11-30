# V0.2.4 数据结构

## SQLite 表

| 表 | 主键 | 内容与约束 |
|---|---|---|
| papers | arxiv_id | 主体首次和最近发现时间，latest_version_no 指向已知最大版本号，延迟外键与版本行在同一事务提交 |
| paper_versions | version_id | 主体外键，(arxiv_id, version_no) 唯一，document_id 唯一，元数据 JSON、相关性 JSON、版本级发现时间 |
| artifacts | (version_id, kind) | 版本外键。kind 为 pdf 或 pages，记录状态、相对路径、SHA-256、字节数、来源 PDF SHA-256、解析器版本、配置哈希、页数和错误 |
| ingestion_runs | run_id | 命令、参数、UTC 时间、运行状态与阶段统计 |
| run_events | event_id | 运行外键，可选版本外键，阶段、结果、时间与详情。保存逐条拒绝、下载尝试、错误、缓存命中和导出排除 |

数据库使用外键、参数化 SQL 和 WAL。导入在事务内逐行处理，坏行仅记录行号和错误。完整运行的摘要和每次重复导入的细节可独立查阅。当前 schema 以 V0.2.2 为首次 SQLite 版本。

元数据 JSON 包含兼容字段 arxiv_id、version_id、title、abstract、authors、published、updated、categories、doi、journal_ref、source_url、pdf_url、topics、source，以及 document_id、license、publication_status。缺失 DOI、日期、摘要可为空，缺失列表变成空列表。DOI 去掉常见 URL 或标记前缀并转小写。publication_status 与 license 默认为 unknown。人工核验后可显式提供相应值和 HTTPS 证据字段 publication_status_verified_source 或 license_verified_source，流水线记录来源而无需联网。记录的许可由人核验。

同一 arxiv_id 的多个版本保留独立产物。新版本以数字后缀大小判定。重复导入更新 last_seen_at，保留 first_seen_at、分类及已有产物。版本相同的标签来源可合并，最新已知版本指针不会被旧版回退。不同 arXiv ID 间的论文替代关系留作后续元数据扩展，当前可在报告中检查相似条目。

## 产物和标识

| 产物 | 示例 |
|---|---|
| 文献版本 ID | arxiv:quant-ph/9711021v1 |
| 本地 PDF | raw/pdf/quant-ph__9711021v1.pdf |
| 页级解析 | processed/pages/quant-ph__9711021v1.jsonl |
| 导出页 ID | arxiv:quant-ph/9711021v1:p3 |

旧式 arXiv ID 内的斜杠保留在逻辑 ID 和官方链接内，文件名用双下划线代替。导出页 ID 的 p3 指 PDF 物理第三页。比对 version_id 和 pdf_sha256 可定位并验证原始版本。

页级记录包含 document_id、arxiv_id、version_id、source_url、pdf_sha256、parser_name、parser_version、page_number、raw_text、cleaned_text、blocks、section_hint、quality_flags。块以 PyMuPDF 原始顺序存储，source_index 记录提取位置，reading_order 记录重排位置。bbox 按 PDF 点计，采用 PyMuPDF 的左上原点坐标系。原始文本保留换行与块内容，清洗文本执行 NFC 和空白归一化。公式和扫描疑点体现在启发式质量标记中。

导出文件每行对应一个页面，包含 doc_id、paper_id、version_id、title、authors、published、section_hint、page_number、text、source_url、pdf_sha256、relevance_labels、quality_flags、license。版本按 arXiv ID 排序，页面按物理序排列。重新导出时不会写入运行时间，因而输入、解析版本和配置相同的导出可逐字节比较。
