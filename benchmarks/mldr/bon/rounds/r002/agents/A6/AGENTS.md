# r002 · A6 · 保护首位的条件融合

本任务书面向被指派的子 Agent。主 Agent 负责独立审核和最终决策。先读仓库根目录的 `BEST_OF_N.md` 和本轮 `ROUND.md`、`DOD.md`。若工作树内的 `benchmarks/mldr/bon/ASSIGNMENT.md` 与本任务不一致，停止实验并报告绑定冲突。

## Goal · 目标

让首位判断与后续召回使用不同的上下文信号。

## Scope · 范围

固定 M 请求。以 F+B 为起点，探索同请求的首位或头部保护，可使用已付费的局部与原始信号。

仅在当前工作树的 `benchmarks/mldr/bon/rounds/r002/agents/A6/` 内写文件。只用分发的 explore。禁止查看验证、内部确认、跨数据集和 MLDR Test 结果，禁止读取其他候选实现或调用 GPU。公共评估器、基线、数据、主审记录及原项目代码只读。

## Ownership · 负责内容

设计可解释的头部选择，保留后排文档奖励。考虑原始与局部首位冲突。若学习，必须来源分折、训练折拟合及保存冻结权重。

提交一个主候选。实现、参数、权重和测试放入 `submission/`，入口为 `method.py`。探索记录与逐查询结果放入 `artifacts/<唯一试验名>/`。记录所有尝试和失败，不能只返回最好的试验。

## Verification · 验证

与 M 原加分、M 无加分及去掉头部干预的同预算规则比较。检查被保护和被误伤的条数、候选唯一性及文档覆盖。

在仓库根目录使用项目 Python 3.11 环境。每次试验更换最后一个短名称。

```powershell
$bon = 'benchmarks/mldr/bon'
python -B -m pytest -q -p no:cacheprovider "$bon/rounds/r002/agents/A6/submission"
python -B "$bon/bon.py" trial r002 A6 v01
```

## Return · 返回

一个主候选，首位与整体取舍、反例及后续是否值得学习的依据。

按本轮 `RETURN_TEMPLATE.md` 写入自己的 `RETURN.md`，给出成功或阻塞结论、可复跑命令、路径、提交摘要和下一步。不自行晋级、合并、提交或推送。工作树保留到主 Agent 核验收件。
