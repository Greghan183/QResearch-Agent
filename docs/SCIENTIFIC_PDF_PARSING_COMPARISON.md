# 数学与表格解析对照

复用 10 篇论文和 12 个实际 Poppler 渲染、PyMuPDF 正文与候选表格提取页。原页视觉判断有 4 个表格，自动提取产生 14 个候选区域。页、字符量及成本见 parser_comparison.json。现在没有人工核对的单元格与公式准确率。

当前解释器运行 PyMuPDF CPU，Docling／MinerU 均未安装。原适配需要显式本地后端及权重，尚无本轮可用资源。隔离 Chunk 与各原始可检索集合无 ID 交集。可检索风险正文与隔离另计。原有真实正文探针可进 Registry，数学前置继续给出 UNVERIFIED_MATH。
