# r002 · A3 · 保留来源多样性

本任务书面向被指派的子 Agent。主 Agent 负责独立审核和最终决策。先读仓库根目录的 `BEST_OF_N.md` 和本轮 `ROUND.md`、`DOD.md`。若工作树内的 `benchmarks/mldr/bon/ASSIGNMENT.md` 与本任务不一致，停止实验并报告绑定冲突。

## Goal · 目标

在已有文档奖励基础上显式保护前十的文档多样性。

## Scope · 范围

固定 M 请求，研究文档重复惩罚、保留名额或其他确定性选择规则。仅在请求内取十段。

仅在当前工作树的 `benchmarks/mldr/bon/rounds/r002/agents/A3/` 内写文件。只用分发的 explore。禁止查看验证、内部确认、跨数据集和 MLDR Test 结果，禁止读取其他候选实现或调用 GPU。公共评估器、基线、数据、主审记录及原项目代码只读。

## Ownership · 负责内容

提出一种约束排序，处理文档少、重复多、候选刚好十段等情况。

提交一个主候选。实现、参数、权重和测试放入 `submission/`，入口为 `method.py`。探索记录与逐查询结果放入 `artifacts/<唯一试验名>/`。记录所有尝试和失败，不能只返回最好的试验。

## Verification · 验证

对照 M 原奖励和无奖励，列明文档覆盖、分组退化、首位变化和收益代价。

在仓库根目录使用项目 Python 3.11 环境。每次试验更换最后一个短名称。

```powershell
$bon = 'benchmarks/mldr/bon'
python -B -m pytest -q -p no:cacheprovider "$bon/rounds/r002/agents/A3/submission"
python -B "$bon/bon.py" trial r002 A3 v01
```

## Return · 返回

可复核的多样性规则、边界测试及保留条件。

按本轮 `RETURN_TEMPLATE.md` 写入自己的 `RETURN.md`，给出成功或阻塞结论、可复跑命令、路径、提交摘要和下一步。不自行晋级、合并、提交或推送。工作树保留到主 Agent 核验收件。
