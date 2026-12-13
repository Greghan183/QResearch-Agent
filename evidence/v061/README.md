# V0.6.1 测试与实验结果

发布副本定向离线回归 **117 项通过、14 个子用例通过**。Windows Python 3.12，使用模拟回执或本地合成测试证据。测试不产生真实模型请求。以下命令从仓库根运行。

```powershell
python -m pytest -q -p no:cacheprovider tests/test_production_revision.py tests/test_research_intent.py tests/test_research_session.py tests/test_router.py tests/test_retrieval_v04.py tests/test_scientific_rag.py tests/test_question_contract.py tests/test_partial_release.py tests/test_structured_comparison.py tests/test_web_demo.py tests/test_evidence_packing.py tests/test_evidence_replacement.py tests/test_retrieval_diagnosis.py
```

定向集覆盖检索筛选、重排序接口、证据装配、论文指代、题意、引用、拒答和部分交付，以及本轮新增的 QA 对象、专业短答案与数值边界回归。完整归档测试需要独立保存的历史语料、冻结实验和评测题。公开克隆的全量尝试遇到缺失的历史档案测试，并在结束前停止。本次发布验证以定向测试为准。

历史验收分别记录，测试集合可能重叠。V0.6 本机回归为 76 项、7 个子用例。V0.6.1 审核准备为 26 项、2 个子用例。V0.6.1 QA 生产调整为 5 项离线回放。带本地档案的历史真实推理和完整评测使用各自的账本。

[公开汇总数据](metrics.json) · [第三次进度报告](../../docs/PROGRESS_REPORT_03.md) · [第三轮试产报告](../../docs/QUANTUMQA_THIRD_PILOT_REPORT.md)
