# r003 · A6 · 固定组合与消融

本任务书面向被指派的子 Agent。主 Agent 负责独立审核和最终决策。先读仓库根目录的 `BEST_OF_N.md` 和本轮 `ROUND.md`、`DOD.md`。若工作树内的 `benchmarks/mldr/bon/ASSIGNMENT.md` 与本任务不一致，停止实验并报告绑定冲突。

## Goal · 目标

检验上一轮开关直接配合上一轮选段是否互补。

## Scope · 范围

唯一主提交严格采用公共定义的 A6。不得搜索阈值、更改权重或使用本轮动态奖励。

仅在当前工作树的 `benchmarks/mldr/bon/rounds/r003/agents/A6/` 内写文件。只用分发的 explore。禁止查看验证、内部确认、跨数据集和 MLDR Test 结果，禁止读取其他候选实现或调用 GPU。公共评估器、基线、数据、主审记录及原项目代码只读。

## Ownership · 负责内容

全开 K+B、恒关 M 内 3D+B、r002 A5（开启 M 的 F+B）、关时保留独立前十、同开关两路去 B、等平均 token 和等触发随机开关的解析期望。

提交一个主候选。实现、参数、权重和测试放入 `submission/`，入口为 `method.py`。探索记录与逐查询结果放入 `artifacts/<唯一试验名>/`。记录所有尝试和失败，不能只返回最好的试验。

## Verification · 验证

核对两路逐条请求、关闭零局部费用与额外 D 读取，原 A5 与组合相同的关闭排名，首位、召回、来源及尾部。

在仓库根目录使用项目 Python 3.11 环境。每次试验更换最后一个短名称。

```powershell
$bon = 'benchmarks/mldr/bon'
python -B -m pytest -q -p no:cacheprovider "$bon/rounds/r003/agents/A6/submission"
python -B "$bon/bon.py" trial r003 A6 v01
```

## Return · 返回

一个固定主方案、上述对照、开关两组质量代价与复现证据。

按本轮 `RETURN_TEMPLATE.md` 写入自己的 `RETURN.md`，给出成功或阻塞结论、可复跑命令、路径、提交摘要和下一步。不自行晋级、合并、提交或推送。工作树保留到主 Agent 核验收件。
