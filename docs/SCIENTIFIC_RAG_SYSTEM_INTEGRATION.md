# Scientific RAG 集成验收

Baseline 保留 Data-2.2、Dense Top-5、4096。独立 Scientific RAG 支持开放 500 篇、原 Router、精确版本、Dense 或 BM25/RRF、CUDA Reranker、每范围 Top-30→5、P0 和 8192。普通回答输出 400，比较配置 1024。实际 ChatML、Schema 和输出使用 Qwen tokenizer 复算，原科学发布门禁保留。

| 入口 | 任务 | 检索状态 | Registry | 答案生成／核验请求 | 发布 |
|---|---|---|---:|---:|---|
| cli-receipts | ask | evidence_ready | 70 | 2 | answer |
| cli-receipts | ask | evidence_ready | 72 | 0 | 无正式交付 |
| cli-receipts | compare | evidence_ready | 97 | 0 | 无正式交付 |
| cli-receipts | compare | evidence_ready | 97 | 0 | 无正式交付 |
| cli-receipts | retrieve-evidence | evidence_ready | 70 | 0 | 无正式交付 |
| web-receipts | ask | evidence_ready | 60 | 0 | 无正式交付 |
| web-receipts | ask | evidence_ready | 60 | 2 | answer |

Streamlit AppTest 通过实际 chat_input 走真实自动 Router，识别为全库科研问答，另用一次路由请求。内置浏览器到达本机服务但未观察到控件渲染。已交付两份实际科研回答仍待独立科学审核。跨论文比较优先完成双侧检索与装配，剩余一次不足以为比较预留生成及核验。I06-C 样本筛除与物理过程混淆的风险保留。

总计科研模型请求 5，累计 97。运行回执见 web_cli_runtime_results.json。回归摘要 76 passed, 7 subtests passed in 16.68s
