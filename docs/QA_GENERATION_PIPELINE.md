# 本地证据驱动问答

复用原有 SQLite TaskQueue、语料快照验证与 llm_client.py。按作品划分生成、开发与独立评测来源，再从可用正文选取带页码和偏移的证据。主试点先定位引句，再由本地 Qwen 生成围绕一个论断的短问答。语义筛查另行调用同一个模型。

账本记录原始响应、拒收、超时和预算。任务键绑定语料快照、证据内容与位置、模型权重摘要、推理设置和 Prompt 版本。已保存的有效响应可离线复用。进程在响应写入前中断的请求可能已消耗预算，租约到期后可有限重试。预算额度按上下文和输出上限预留，实际消耗以 Ollama 返回的 token 为准。

~~~bat
set "QPY=python"
set "PYTHONUTF8=1"
set "QR=%CD%\local-runs\campaign-v028\qa-pilot"
set "QS=%CD%\local-runs\campaign-v027-20\snapshots\corpus-pilot\5cd996f54d1a7984cbacb98968e44877a69ab452a3f276bfe15caacf7439b7c8"
"%QPY%" -B -m qa_generation.pipeline check
"%QPY%" -B -m qa_generation.pipeline plan --snapshot "%QS%" --baseline data\baseline_qa.json --target-qa 100
"%QPY%" -B -m qa_generation.pipeline status --output-dir "%QR%"
"%QPY%" -B -m qa_generation.pipeline resume --output-dir "%QR%" --offline
"%QPY%" -B -m qa_generation.pipeline review-export --output-dir "%QR%"
"%QPY%" -B -m qa_generation.pipeline verify --output-dir "%QR%"
~~~

在线 resume 省略 --offline。大规模 run 要求 --previous-qa 与 --corpus-quality 提供已有阶段验证和真实审核决定。plan 和 run --dry-run 无模型调用。 [Ollama 本地结构化响应](https://docs.ollama.com/capabilities/structured-outputs)
