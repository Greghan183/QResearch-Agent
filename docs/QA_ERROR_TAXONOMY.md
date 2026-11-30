# 科研问答错误分类

本文为公开副本。原始实验文件、论文段落和逐题审核仅在本地归档。可访问的统计见 [公开汇总索引](../evidence/v0291/README.md)。

| 层 | 标签 |
|---|---|
| 文档证据 | REFERENCE_POLLUTION、ACKNOWLEDGEMENT_POLLUTION、TOC_POLLUTION、TRUNCATED_EVIDENCE、TABLE_STRUCTURE_LOSS、MISSING_SYMBOL_DEFINITION、FORMULA_PARSE_ERROR |
| 问答质量 | INVALID_QUESTION、QUESTION_ANSWER_TAUTOLOGY、LOW_INFORMATION_GAIN、UNCLEAR_CONTEXT、INCOMPLETE_ANSWER、TERMINOLOGY_ERROR、SEMANTIC_DUPLICATE |
| 科研论断 | UNSUPPORTED_CLAIM、CLAIM_QUOTE_MISMATCH、SCIENTIFIC_OVERGENERALIZATION、MISSING_THEOREM_CONDITION、QUANTIFIER_ERROR、MODALITY_ERROR、NUMERIC_ERROR、TEMPORAL_SCOPE_ERROR |
| 数据管理 | REVIEW_CONTENT_MISMATCH、QUESTION_TYPE_IMBALANCE、DIFFICULTY_IMBALANCE |

同一记录允许多个标签。意见关键词命中记录相应句段与自动映射来源。历史内容检测单独读取原始问答和实际 PDF 证据，不接收人工决定作为规则输入。原始人工决定保留在独立字段。题型与难度失衡在集级分布中描述。各项计数见 [公开汇总](../evidence/v0291/human_review.json) 和 [公开汇总](../evidence/v0291/human_review.json)。

词表可提示零差测量、环面码、检错码等术语。缩写定义仍须由同一论文的真实段落支持。质量规则可单独触发复核；在本次训练反馈反复定位过的历史样本上报告的重合计数属于开发集诊断。
