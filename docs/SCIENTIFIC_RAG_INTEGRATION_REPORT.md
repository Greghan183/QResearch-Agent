# Scientific RAG 实验配置集成

## 启动与生效范围

在项目目录使用现有 LangChain 解释器。两个原有入口采用原默认配置。Scientific RAG 通过独立进程启动，沿用现有 CLI 参数、Web Router、来源校验、核验与发布门禁。独立启动可以继续用原路径按原哈希复现历史实验。

```powershell
python -m scientific_rag.experimental_entry cli retrieve-evidence "这篇论文的主要方法是什么？" --paper 2002.00362v5
python -m scientific_rag.experimental_entry web --server.address 127.0.0.1 --server.port 8501
```

默认 Web 地址为 http://127.0.0.1:8501。CLI 示例只检索。入口读取两份本地配置，启用实验链路时验证固定 Reranker 权重及 tokenizer 文件摘要。每个论文范围独立用 BGE-M3/Qdrant 召回最多 30 个 Chunk，CUDA 上用现有 Cross-Encoder 排序后截为 5 个。对照路由、问题对象与论文约束仍走现有入口。 [入口](../scientific_rag/experimental_entry.py) · [实验配置](../configs/scientific_rag_profile.json)

## 离线回放

实际通过 CLI、Web workspace、复制的冻结 Qdrant 和冻结查询向量执行。模型传输使用受控测试替身，只记录真实工作流准备的调用参数。回放未消耗本地或远端 LLM。

| 案例 | 执行范围 | Registry | ChatML tokens | Schema tokens | 生成限额 | 总上下文 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| I03 | 单篇精确版本 | 67 | 4,083 | 362 | 400 | 8,192 |
| I04 | 两篇精确版本 | 84 | 4,613 | 555 | 1,024 | 8,192 |

装配对每个拟加入的证据单元按真实 tokenizer 及对应 Schema 检查；生成和核验调用前复算消息封装、Schema、输出和安全预留。保留原论断、证据版本及发布判断。I06-C 的科学错误放行依然是已知风险，采用新启动配置不代表科学正确率提升。 [回放回执](../local-runs/data30-execution/integration_validation.json)

[本轮历史保护校验](../local-runs/data30-execution/integrity_after.json)


## 实际运行检查

本地依赖目录 `local-runs\data30-execution\web-deps` 装入项目锁定的 Streamlit 1.68.0。用 LangChain 解释器运行上面的 Web 命令前，可将该目录设为当前终端的 `PYTHONPATH`。Streamlit 启动先遇到隔离依赖路径误触发开发模式，补充明确启动参数后在 8513 端口返回 HTTP 200。健康检查结束后测试服务关闭。

真实 CUDA 重排的复测复用了冻结向量，CLI 前五 Chunk 顺序与冻结分数回放一致，单篇和双篇 Registry 分别仍为 67 和 84。全部 60 项必要回归通过，其中 4 项 Streamlit AppTest 已从跳过转为执行通过。实际 Web/CLI 推理未在本轮发出，历史 721 项对象哈希一致。

[CUDA 回放](../local-runs/data30-execution/integration_validation_real_reranker.json) · [Web 健康回执](../local-runs/data30-execution/web_health.json) · [回归日志](../local-runs/data30-execution/regression_with_streamlit.log)
