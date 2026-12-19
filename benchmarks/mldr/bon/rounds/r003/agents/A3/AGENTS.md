# r003 · A3 · 文档分布与集中程度

本任务书面向被指派的子 Agent。主 Agent 负责独立审核和最终决策。先读仓库根目录的 `BEST_OF_N.md` 和本轮 `ROUND.md`、`DOD.md`。若工作树内的 `benchmarks/mldr/bon/ASSIGNMENT.md` 与本任务不一致，停止实验并报告绑定冲突。

## Goal · 目标

检验种子分布和来源集中度能否校准奖励。

## Scope · 范围

固定 K，研究来源数、分布、集中度、重复证据等。

仅在当前工作树的 `benchmarks/mldr/bon/rounds/r003/agents/A3/` 内写文件。只用分发的 explore。禁止查看验证、内部确认、跨数据集和 MLDR Test 结果，禁止读取其他候选实现或调用 GPU。公共评估器、基线、数据、主审记录及原项目代码只读。

## Ownership · 负责内容

给出与简单恒定缩放有区别的机制，说明重复段及极端分布的处理。

提交一个主候选。实现、参数、权重和测试放入 `submission/`，入口为 `method.py`。探索记录与逐查询结果放入 `artifacts/<唯一试验名>/`。记录所有尝试和失败，不能只返回最好的试验。

## Verification · 验证

同 K 三项对照。按集中度或不同来源数比较覆盖、正段与首位。

在仓库根目录使用项目 Python 3.11 环境。每次试验更换最后一个短名称。

```powershell
$bon = 'benchmarks/mldr/bon'
python -B -m pytest -q -p no:cacheprovider "$bon/rounds/r003/agents/A3/submission"
python -B "$bon/bon.py" trial r003 A3 v01
```

## Return · 返回

一个确定的分布规则及集中和分散两类反例。

按本轮 `RETURN_TEMPLATE.md` 写入自己的 `RETURN.md`，给出成功或阻塞结论、可复跑命令、路径、提交摘要和下一步。不自行晋级、合并、提交或推送。工作树保留到主 Agent 核验收件。
