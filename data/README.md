# 评估数据

smoke_qa.json 是独立的调试题。正式无检索基线使用已经核验的 20 道独立评测题和评分点，保存在本地 data/baseline_qa.json。持有档案时可用 evaluation.evaluate 的 --check-only 检查。公开检出缺少本地评测或实验档案时，相关回归用例会标记跳过。后续 RAG 索引保持独立评测 QA 隔离。

[公开实验汇总](../evidence/v0291/README.md)
