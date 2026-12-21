# Evidence-Guided Scientific QA 开发快照

本分支保存 V0.6.0 的可选证据引导模块和离线回归测试。日常 CLI 与 Web 继续沿用原有默认配置。

| 模块 | 用途 |
| --- | --- |
| `question_planner.plan_question` | 从题面构造问题类型、论文范围、必要条件线索及比较维度 |
| `evidence_extractor.pack` | 在 P0 和提取式装配之间选择，保留精确版本、物理页及原文字符跨度 |
| `comparison_planner.retrieve` | 按精确论文版本独立检索，为双论文比较保留证据归属 |
| `answer_generator_v060.run` | 生成带证据槽的结构化回答，通过原有 V0 门禁核验后发布 |
| `answer_repair.execute` | 可选的单次修复，需要单独计量的第二轮客户端，修复后仍完整核验 |

离线回归入口

```cmd
python -m pytest -q tests/test_v060_scientific_qa.py
```

在 20 道开发题上，P0 和新装配均保留 22 个登记原文跨度中的 14 个。两道本地模型测试分别出现一次术语错误放行和一次修复后仍存在的双论文结构错误。当前推荐保留 P0 默认配置，独立科研盲审仍待完成。
