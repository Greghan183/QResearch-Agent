# 公开量子 QA 数据审核

实际读取官方训练预览 79 行，导入隔离候选 38 条。通过声明许可、问题和答案字段筛查，仍缺精确版本、页码、字符跨度与逐字证据。例如同一摘要 URL 同时用于 Eastin–Knill 与魔态培养，不能据此确认每条事实。正式准入 0。

经 49 个历史唯一问题精确去重。BGE-M3 实际向量编码 87 次，耗时 7.56 秒。达到疑似重合阈值 0 条。该阈值检查覆盖当前归档，后续仍需人工确认评估隔离。

固定版本 6c71e31cdd1ce866628bc6c1ea79fedf2184c63a。另外下载的上游测试 Parquet 保持隔离。训练文件首次不完整，最终隔离导入来自可复核的官方预览 JSON。

- Neura Parse 声明 CC BY 4.0。发布卡列 109,594 行和 35,718 条 qa_open，Parquet 及结构化问答。只隔离导入小样本，科学来源未绑定到原页。 [Neura Parse FTQC 发布页](https://huggingface.co/datasets/Neura-parse/fault-tolerant-quantum-computing)
- 科研推理数据。逐条核对许可、数学依据和重复仍待完成，本轮未导入。 [IAI-USTC QuantumQA 发布页](https://github.com/IAI-USTC-Quantum/QuantumQA)
- 发布者从开放课程整理 769 道选择题，注明评估用途。未纳入训练候选。 [QuantumBench 发布页](https://github.com/shunyaist/QuantumBench)
- CC BY 4.0，多模态校准评估，243 条基准记录及 1,458 条 QA，须保留图片和量表。 [NVIDIA QCalEval 发布页](https://huggingface.co/datasets/nvidia/QCalEval)
- 旧课程 Notebook，有电路练习。题级许可、答案绑定及总数量尚未核实。 [Qiskit Textbook labs 发布页](https://github.com/Qiskit/textbook/blob/main/notebooks/ch-labs/README.md)
- 现代课程正文、视频和代码。可作课程参考，未确认相关内容作为可再分发 QA 的许可。 [IBM Quantum Learning 发布页](https://www.ibm.com/quantum/blog/understanding-quantum-information-and-computation)
- 量子算法及代码任务，代码仓库注明 MIT。评估格式与来源要求不同，本轮未导入。 [QCircuitBench 发布页](https://github.com/EstelYang/QCircuitBench)
