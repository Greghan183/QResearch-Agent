# 科研问答误路由修复

## 根因

同一复现题「稳定子码的子空间验证有哪些策略？」的两次历史模型回执都返回了结构正确但语义错误的 find。旧校验层没有检查用户是否真的索要论文清单。任务分派因此执行 search_papers，直接返回六条书目、可用摘要和全文状态，生成及核验均为零次。前端按任务结果显示文献列表。该路径没有 return_direct；提前返回来自互斥的任务分派，发生在正文检索和流式或结构化回答处理之前。[历史路由](../local-runs/campaign-data-2-2/web-rc01/routing/route-97be3789050f/routing_result.json) · [历史工具回执](../local-runs/campaign-data-2-2/web-rc01/tool-85747e125145/tool_call.json)

## 修复后

结构化路由先区分交付物，程序校验书目意图。策略、概念区别和原理类科研问题进入全库正文问答。科研探索复用正文问答，文献查找仍可独立执行。单篇分析和双篇比较继续沿用原工作流。只给出 arXiv 基础编号时，只有冻结库存在唯一准入全文版本才解析为精确版本；多版本和缺全文均要求澄清。

全文流程由 BGE-M3、Qdrant Dense 排序、准入 PDF Chunk、证据交替装配与去重、预算校验、结构化生成、科学核验和发布组成。当前主路径无稀疏和 Dense 混合检索或独立模型重排序，本次保留冻结索引和检索配置。书目关键词排序继续用于文献清单，全库科研问答直接在准入全文索引查找相关论文及片段。

前端先展示已发布 Markdown 正文，再展示按论文归并的参考文献和 PDF 物理页链接。引文、证据、核验及工具耗时可展开。书目区分全文、仅书目与带摘要的未入库文献；PDF 索引明确标记的摘要章节单独标注。数学沿用 Streamlit Markdown，符合原证据门禁时才随答案发布。双篇比较保留原结构化展示。

## 六题验收

下表使用冻结 Data-2.2 真索引。第 1 题使用历史模型误判回执，第 2–6 题使用明确标记的模拟路由提案。离线工具测试没有生成、核验或发布科研答案。

| 问题 | 校验后路由及工具 | 论文数 | Chunk | Registry |
| --- | --- | ---: | ---: | ---: |
| 1 稳定子码子空间验证策略 | ask_corpus → retrieve_evidence | 1 | 5 | 45 |
| 2 量子态验证和量子子空间验证区别 | ask_corpus → retrieve_evidence | 4 | 5 | 39 |
| 3 谱隙为何重要 | ask_corpus → retrieve_evidence | 5 | 5 | 41 |
| 4 推荐量子子空间验证论文 | find → search_papers | 6 条列表结果 | 0 | 0 |
| 5 解读 2410.12551 | analyze → dimension_evidence，锁定 2410.12551v1 | 1 | 5 | 38 |
| 6 比较 2409.19699 和 2410.12551 | compare → compare_papers，锁定 2409.19699v2 和 2410.12551v1 | 2 | 10 | 40 |

五道正文检索题的来源跨度分别回定位 48、41、42、38、40 个，校验了论文版本、物理页、字符范围、跨度 ID 和 PDF 哈希。[离线回执](../local-runs/research-qa-fix/offline.json) · [引文审计](../local-runs/research-qa-fix/audit.json)

第 1 题的新真实路由直接返回 ask_corpus。首次真实生成因同一候选用分号分隔测量步骤和通过条件，被原门禁解析为两条论断并以 invalid_candidate_claim 拒答。明确单句格式后，复用真实路由补验，执行正文检索、生成和科学核验，最终为 answer / model_verified。两条最终引用 E19 和 E22 来自 2409.19699v2 的第 3 页和第 1 页，下面的三个原文分段均通过回定位。Streamlit AppTest 用真实发布回执验证了正文、参考文献、引用折叠区及工具耗时；数学回归用模拟回执验证了数学 Markdown 的保留。第 2–6 题未做真实生成及核验。[首次真实运行](../local-runs/research-qa-fix/receipts/ask-3310e361b15d/tool_call.json) · [最终发布回执](../local-runs/research-qa-fix/format-check/receipts/ask-f8c440d78d08/tool_call.json)

**129 项离线回归、18 个子用例通过。**真实本机模型共调用 4 次，其中路由 1 次、生成 2 次、科学核验 1 次，计 6,101 输入 token、584 输出 token 和 22.83 秒调用耗时。

## 修改文件

- [router.py](../scientific_rag/router.py)、[session.py](../scientific_rag/session.py) 增加书目意图校验、科研探索、精确版本解析和会话衔接。
- [evidence_first.py](../scientific_rag/evidence_first.py) 增加策略归纳和单句生成格式要求。
- [backend.py](../web_demo/backend.py)、[app.py](../web_demo/app.py) 接通探索任务、参考文献和证据来源显示。
- [test_research_intent.py](../tests/test_research_intent.py) 覆盖误路由、六题分流、版本消歧以及数学 Markdown 和引用显示。

## 尚存问题

复现题的五个 Dense 命中均来自同一篇论文，尚未覆盖跨论文综述。发布回答描述了稳定子群随机测量、图码着色和 CSS XZ。第二条将生成元与稳定子群并列在同一句，未清楚区分原文中的两种通用策略，模型核验放行了这一表述。独立人工科学审核仍待完成。部分 PDF 缺少规范章节名，这些证据以物理页、字符范围和 PDF 哈希定位。
