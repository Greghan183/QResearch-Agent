# Windows 上运行 V0.2.7

进入包含 README.md 的项目根目录。公共版本提供源码、配置和测试，真实书目、PDF 和实验档案通过本地路径提供。使用 Python 3.12，先核对依赖，然后运行本机预检和测试。这组测试不会使用真实 LLM 服务。

```bat
set "QRPY=python"
set "PYTHONUTF8=1"
"%QRPY%" -m pip install -r requirements.txt
"%QRPY%" -B -m ingestion.scale_pipeline check
"%QRPY%" -B -m unittest discover -s tests -v
```

原有 SQLite、原始 PDF 和解析缓存齐备后，可将它们的根目录作为 `--baseline`，并将 `--root` 指向新的实验目录。缺少这组基准时可直接构建元数据和摘要快照。

```bat
set "QRINPUT=%CD%\metadata\candidates.v027.audit.jsonl"
set "QRRUN=%CD%\..\QResearch-v027-experiments\metadata"
"%QRPY%" -B -m ingestion.scale_pipeline audit --input "%QRINPUT%"
"%QRPY%" -B -m ingestion.scale_pipeline plan --input "%QRINPUT%" --target-papers 20
"%QRPY%" -B -m ingestion.scale_pipeline run --root "%QRRUN%" --input "%QRINPUT%" --target-papers 20 --metadata-only --offline
"%QRPY%" -B -m ingestion.scale_pipeline resume --root "%QRRUN%" --offline
"%QRPY%" -B -m ingestion.scale_pipeline verify --snapshot "%QRRUN%\snapshots\corpus_pilot\feedfcbef8a504d73575e82f278cd9dc2907f5d567e1d290b6f4cbda880e0b69"
```

该快照 ID 对应历史本地书目、默认配置和种子 27。更换输入或配置时，用运行输出的 `path` 验证。

若恢复了五份原始文件和数据库，在新目录复跑缓存。

```bat
set "QRBASE=%CD%\data\corpus"
set "QRFULL=%CD%\..\QResearch-v027-experiments\pdf-pilot"
"%QRPY%" -B -m ingestion.scale_pipeline plan --baseline "%QRBASE%" --input "%QRINPUT%" --target-papers 20
"%QRPY%" -B -m ingestion.scale_pipeline run --baseline "%QRBASE%" --root "%QRFULL%" --input "%QRINPUT%" --target-papers 20 --offline --parser-cache "%QRBASE%"
"%QRPY%" -B -m ingestion.scale_pipeline resume --baseline "%QRBASE%" --root "%QRFULL%" --offline
```

## 恢复五份精确版本的基准

```bat
set "QRBASE=%CD%\local-runs\recovered-baseline"
"%QRPY%" -B -m ingestion.recover_baseline --root "%QRBASE%" --search-root "%CD%\local-runs"
"%QRPY%" -B -m ingestion.recover_baseline --root "%QRBASE%" --search-root "%CD%\local-runs" --online
```

恢复入口读取本地候选书目和冻结 SHA-256 清单。默认查找本机哈希匹配的 PDF。显式启用 `--online` 后按官方精确版本 URL 查缺补漏。若字节不同，恢复报告会为新基准记录独立身份。`reports/baseline_recovery.json` 保存每篇的哈希、来源、物理页和解析状态。完整试点用恢复目录作为 `--baseline` 与 `--parser-cache`。基准只有部分有效 PDF 时，可显式加 `--allow-partial-baseline` 启动降级试点。 [本机验收](docs/V0.2.7_LOCAL_ACCEPTANCE.md)

## 专业解析设备

专业后端需要独立安装的 Docling 2.153.0 或 MinerU 4.2.3，以及事先放置的本地权重。可通过 `QRESEARCH_DOCLING_PYTHON`、`QRESEARCH_DOCLING_MODELS`、`QRESEARCH_MINERU_PYTHON` 和 `QRESEARCH_MINERU_MODELS` 指定各自解释器与模型目录。MinerU worker 使用本地 SDK、basic tier 与 Torch 小模型后端。

```bat
"%QRPY%" -B -m ingestion.parser_runner check --device cuda
"%QRPY%" -B -m ingestion.parser_runner parse --data-dir "%QRBASE%" --backend docling --device cuda --paper-id 2410.12551v1 --page-range 1,3
"%QRPY%" -B -m ingestion.parser_runner parse --data-dir "%QRBASE%" --backend mineru --device cuda --paper-id 2410.12551v1 --page-range 1,3
```

`cpu` 为默认值，`auto` 在后端解释器的 CUDA 核函数探测通过后才选择 CUDA。显式 `cuda` 在探测失败时报告 unavailable。试点用 `--parser-device` 传入同样的选项。专业 worker 禁用远端解析和外部插件，拦截 Python 层网络与子进程。真实模型验收建议在操作系统阻断后端进程网络的环境中执行，因为 Python 审计无法控制第三方原生网络调用。 [Docling 加速选项](https://docling-project.github.io/docling/usage/gpu/) · [MinerU 官方发布](https://github.com/opendatalab/MinerU/releases)
