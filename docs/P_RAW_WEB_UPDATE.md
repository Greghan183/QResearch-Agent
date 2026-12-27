# P‑Raw 实验与 Web 工作区更新

## 可选证据绑定路径

`scientific_rag/p_raw.py` 保留原始证据块用于生成，按论断绑定已入册的原句进行 V0 核验。需要补齐科学对象或连续公式时，仅使用本次冻结输入中的相邻原文，核对来源、字符跨度及既有风险状态。双论文各自绑定出处并检查两侧证据。明确要求逐篇说明的题目可在两侧核验通过后交付完整回答。真正要求横向比较时，仍需核验比较链接。

P‑Raw 当前作为可选实验模块供复现，日常 P0/V0 默认配置及数学门禁沿用原规则。

## 有限开发验收

| 案例 | 已确认结果与适用限制 |
| --- | --- |
| C02 | 相邻同对象原句能够合并进入核验。历史循环群码距错绑仍被拦截，最新候选涉及过强的必要性结论，完整候选仍未发布。 |
| C06 | 合并连续公式原文后，归档核验回放消除了数值一致性告警。未核验数学风险继续阻止发布。 |
| C08 | 双论文分别引用 E106、E117、E118，单次真实 V0 确认两条论断及条件。原实测交付为 `partial`，修复后同回执的离线交付为 `answer`。明确要求比较的离线对照缺链接时保持 `partial`。 |
| C09 | 冻结证据缺少第二篇论文所问的小规模模拟工具，在生成前停止。 |

上述属于开发诊断题。C08 的实际核验与离线发布回放分开记录，尚无独立持出题的科学质量提升统计。原始回执、论文全文和冻结评测材料留在本地档案。

## Web 更新

- 科研对话主页显示实际知识库统计，示例问题填入输入框后由用户确认发送。
- 对话、论文检索和论文比较采用统一楷体、绿色主题和自适应布局。
- 独立论文检索通过文献目录接口查询题名、关键词和精确版本，并保留零推理请求的工具回执。
- 回答引用按已发布结果分组，支持跳转论文物理页；候选草稿格式失败时显示中文原因及核验状态，技术错误码仍可展开查看。

此前一条实验硬件问答中，模型将 arXiv 版本号写入结构化论断正文，触发 `invalid_candidate_claim`，未进入科学核验。此次 Web 更新提供更清晰的说明及已检索原文入口，科研发布规则仍按现有门禁执行。

## 启动与离线测试

在具备本地模型、语料快照及索引的 Python 环境中运行。依赖及模型路径环境变量见 [实验入口](../experiments/README.md)。

```powershell
python -m pip install -r requirements-web.txt
python experiments/v06-data-and-integration/scientific_system.py web
```

已拥有原 Data-2.2 资产的环境也可直接启动原 Web 入口。

```powershell
python -m streamlit run web_demo/app.py --server.port 8510
```

离线回归使用测试夹具和已保存回执，无需新增推理请求。

发布前在 Git 工作树运行了 P‑Raw、科学问答、双论文比较、会话与 Web 相关回归，共 68 项测试和 10 个子测试通过。C08 的真实回执及 C02、C06、C09 的冻结回执离线复现均通过。

```powershell
python -m pytest -q tests/test_p_raw.py tests/test_v060_scientific_qa.py tests/test_web_demo.py tests/test_structured_comparison.py tests/test_research_session.py
```

持有历史验收归档时，可用 `tests/replay_p_raw_archive.py --help` 和 `tests/replay_p_raw_live_receipts.py --help` 查看文件回放入口。回放需要原冻结快照和匹配的 tokenizer。
