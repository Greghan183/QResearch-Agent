# V0.2.7 混合证据模型

沿用现有 `papers`、`paper_versions`、`artifacts`、`ingestion_runs`。增加的 `external_passages` 表位于同一个文献 SQLite 中，只存已经获准的有界本地导入及时间。批处理使用现有 `tasks.db` 单一账本。Work、Version、Source Artifact、Evidence Record 是语料投影，物理布局与 V0.2.6 保持兼容。 [现有数据库](../ingestion/repository.py) · [投影实现](../ingestion/evidence.py)

| 实体 | 主键与内容 |
|---|---|
| Work | `work_id` 从命名空间和原始身份稳定生成，包含规范化 DOI、arXiv 基础 ID、外部 CorpusID（已知时）、作者、题名、主题和发布日期年。唯一匹配的 DOI 可以关联作品；未核对的外部版本仍为空。 |
| Version | `version_id` 为精确 arXiv 版本，关联 work、发布日期、更新时间、PDF SHA-256 和版本状态。不同版本有独立行。 |
| Source Artifact | `artifact_id` 绑定来源、上游 ID、版本、release 和字节/记录哈希。配合 `digest_kind` 区分真实 PDF SHA 与规范化记录哈希。保留 URL、数据集许可、作品许可及许可证据。未知采集时间在内容快照中为空，已提供的外部时间保存于导入 ledger，运行时统计与内容分离。 |
| Evidence Record | `evidence_id` 绑定作品、版本、来源、范围与源位置。包含类型、文字、LaTeX、章节、物理页、框或原始字符位置、偏移坐标系、源引用、内容指纹、解析器/配置、质量、审核、许可及用途。 |

证据范围包括 `metadata`、`abstract`、`fulltext_passage`、`pdf_text`、`equation_candidate`、`verified_equation`、`theorem_condition`、`verified_theorem_condition`。摘要作为摘要证据。外部片段保留源系统坐标与段落；版本、物理页和 bbox 不确定则为空。公式候选和定理条件候选只进入审核用途；`claims.jsonl` 使用精确版本绑定已审核的公式与条件。

## 人工数学审核

先通过 V0.2.6 的公式审核入口确认候选和正确的 LaTeX。然后提供 `--condition-reviews` JSONL，逐条显式给出 `reviewer`、`decision=approved`、`conditions_complete=true`、`equation_candidate_id`、`condition_evidence_ids` 和 `binding_sha256`。当前严格模式要求至少一个可定位条件，公式与条件需来自同一版本。绑定为 `fingerprint([equation_candidate_evidence_id, verified_latex, formula_parser_artifact_sha256, condition_review_binding_sha256_list])`，按提交条件 ID 的顺序。有变化即失败。候选可能需要重新人工标注。 [原公式审核](CORPUS_V2_SCHEMA.md) · [验证实现](../ingestion/evidence.py)

## 确定性快照

快照目录为 `snapshots/<名称>/<完整 SHA-256>`。以清单、文件 SHA-256、字节数及内容排序确定身份，已存在同 ID 时校验后复用。保留旧目录。使用 `--previous` 指定已核验快照时，change manifest 给出新增、删除和内容变化的证据。当前不做 Embedding；未来索引可使用 `snapshot_scope + evidence_id + normalized_content_hash + embedding_model_revision + index_config_hash`。

正文和审核样本只在本地实验目录。摘要随 CC0 元数据交付。包含来源全文的快照不能直接公开，必须按许可另筛选。
