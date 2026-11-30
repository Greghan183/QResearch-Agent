# V0.2.7 规模扩展准备

现有阶段只承诺可重复的计划及五篇缓存试点。对 100、500、5,000 的计算均为基于冻结五篇的投影。它不预测专业解析整体吞吐，也不替代实际下载、质量和版权检查。

- 当前 5 份 PDF 合计 11,579,914 bytes，110 物理页，算术平均约 2.316 MB、22 页。PyMuPDF 已存运行记录的均值用于快速解析场景；专业解析的现存时间来自不同配置、不同运行范围，不套用统一每页常数。
- 5 篇当前 PDF 许可字段均未知。未实测新增下载失败、重试率或合法全文获得率。S3 同配置冷启动收益和专业解析触发率需完整对照与人工校准。
- 在线试点 CLI 需要 20 GiB 可用磁盘再开始请求，运行上限 20 篇且默认离线。Linux 当前约 14.1 GiB，NVIDIA 不可见。现有专业解析适配仍显式采用 CPU。Windows CUDA 支持、单 GPU 任务抢占和 Ollama 资源冲突需要本机独立验证。

## 只读规模计划

```bat
"%QRPY%" -m ingestion.scale_pipeline plan --input reports\v027\candidates.jsonl --target-papers 100
"%QRPY%" -m ingestion.scale_pipeline plan --input reports\v027\candidates.jsonl --target-papers 500
"%QRPY%" -m ingestion.scale_pipeline plan --input reports\v027\candidates.jsonl --target-papers 5000
```

实际候选文件生成了 100 和 500 篇规模的只读名单，5,000 篇目标得到 726 条候选并报告 4,274 条缺口。规则筛选仅是主题预选。建议后续按来源授权、精确版本和文献相关性审查分批，下载串行，CPU 工作者数量由本机内存实测决定。100 篇之前先在 20 篇以内得到真人抽样审核结果、严格集零未审核项、精确来源定位合格及预算充足的证据。 [试点及验收报告](V0.2.7_REPORT.md)
