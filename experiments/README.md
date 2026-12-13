# 实验入口与本地资料

日常入口与实验脚本使用同一套科研问答代码。语料快照、索引、模型权重、冻结评测材料和原始回执保存在各自的本地档案。公开的可重跑回归和项目级结果见 [测试结果](../evidence/v061/README.md)。

## 安装与模型路径

使用 Python 3.12 环境，按需安装 `requirements.txt`、`requirements-rag.txt` 和 `requirements-web.txt`。本机 Ollama 的模型版本与归档记录核对后使用。Windows 默认模型位置可由以下环境变量覆盖。Qwen tokenizer 变量接收文件路径。

| 变量 | 作用 |
|---|---|
| QRESEARCH_BGE_PATH | BGE-M3 模型目录 |
| QRESEARCH_QWEN_TOKENIZER | Qwen tokenizer.json |
| QRESEARCH_RERANKER_PATH | 固定修订版的重排序模型目录 |

## Scientific RAG

```powershell
python experiments/v06-data-and-integration/scientific_system.py --help
python experiments/v06-data-and-integration/scientific_system.py web
python experiments/v06-data-and-integration/scientific_system.py --mode baseline --port 8515 web
python experiments/v06-data-and-integration/scientific_system.py cli retrieve-evidence "逻辑错误率怎么定义？"
```

实验入口读取 `local-runs/v06-data-and-integration/` 中的开放语料清单、快照、索引及许可登记。统一索引构建器读取已有的跨集合归档并复用原始向量。Baseline 使用冻结 Data-2.2。启动服务后访问本机端口 8516 或 8515。科研答复和核验使用本机模型，CLI 的 `--live` 选项才发出科研模型请求。

## QA 生产

```powershell
python experiments/v061-third-pilot/third_pilot.py --help
```

第三轮脚本使用项目本地开放语料、两轮历史审核包、冻结评估对照和冻结任务清单。默认仅准备任务，须拥有对应归档和授权才执行 `--live`。请求上限 60 次，已激活的档案阻止二次执行。模型投票、初筛状态和独立科学审核单列。
