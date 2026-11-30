# 质量与复核

程序校验结构、必填项、中文问题、重复键、引用、证据来源和版本、可信数学使用边界、数值单位、作品划分及基线近似。模型筛查检查论断支持、段落条件、数字单位和表达。同一模型的筛查记为 model_screened。轻量去重采用 Unicode 标准化、文本近似、证据和论断重叠，保留条件及数字不同的记录。

首批 100 条逐条复核。大规模快照按主题、类型、难度和论文来源提供最多 300 条审核样本。人工记录至少包括 qa_id、导出的 binding_sha256、reviewer、decision 和布尔值 evidence_supported。决定可以是 correct、incorrect、unsupported、missing_condition、ambiguous 或 uncertain。人工确认正确且有证据的记录通过审核，其他结果隔离。内容变化时原审核绑定失效。可信数学问答同时要求原始证据与问答通过人工核验。

CMD 可用下列命令导入人工决定。

~~~bat
"%QPY%" -B -m qa_generation.pipeline review-import --output-dir "%QR%" --input 实际人工审核文件.jsonl
~~~

审核准确率和证据支持率按真实分母报告，附描述性 Wilson 区间。没有人审时标记 pending。
