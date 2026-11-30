# QA 证据准入与论断核验

正式生成、修订、导出前的缓存复查，以及 V0.2.9.1 对照重放共用证据门禁。实验 A 保留旧版口径并标记 experiment_only，历史档案继续可读。

证据片段通过原快照、论文版本、PDF 哈希、物理页和字符范围解析。程序标记参考文献条目、行内致谢标题、资助续段、无结构表格和目录所在范围，保留普通正文中的引文编号与附录。领域审核区分密码学的程序混淆和量子比特泄漏。数学表达继续要求严格核验。扩大证据范围时，新引用 ID 绑定新范围及内容哈希，原证据 ID 作为父记录保留。

程序从答案切分带精确字符位置的单元。紧凑验证输出只包含单元编号、引文编号、支持状态和原因枚举。每项答案事实必须覆盖，论断可同时引用多个互补的原文片段。程序复查引文位置、语义风险、数值单位、覆盖率和科研条件。模型从证据提出但答案未声称的论断单独记录。出现未覆盖的真实答案单元或条件不确定时，进入审核。

生产数据集标记当前门禁版本。旧信号、旧格式缓存以及历史 admitted 状态在当前导出时重查。重放缓存只读取真实回执并重新计算门禁。

### Windows CMD

从正式项目根目录执行。compare 默认使用现有 60 条 QA 离线重放。显式 retest 只更新紧凑验证回执，既有回执匹配时复用。

~~~bat
set "PYTHONUTF8=1"
set "QPY=python"
"%QPY%" -B -m qa_generation.feedback_pipeline compare
"%QPY%" -B -m qa_generation.feedback_pipeline compare --retest
"%QPY%" -B -m qa_generation.feedback_pipeline revise
"%QPY%" -B -m qa_generation.feedback_pipeline resume --offline
"%QPY%" -B -m qa_generation.feedback_pipeline status
"%QPY%" -B -m qa_generation.feedback_pipeline compare --help
if not exist "%CD%\t-v0291" mkdir "%CD%\t-v0291"
set "TEMP=%CD%\t-v0291"
set "TMP=%TEMP%"
"%QPY%" -B -m unittest discover -s tests -v
~~~

实验是基于旧版 QA 的开发回归。人工科研正确性与独立泛化能力待后续评测。 [实验报告](V0.2.9.1_REPORT.md)
