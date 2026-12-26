# r002 · A5 · 按需使用局部上下文

本任务书面向被指派的子 Agent。主 Agent 负责独立审核和最终决策。先读仓库根目录的 `BEST_OF_N.md` 和本轮 `ROUND.md`、`DOD.md`。若工作树内的 `benchmarks/mldr/bon/ASSIGNMENT.md` 与本任务不一致，停止实验并报告绑定冲突。

## Goal · 目标

检验更小预算下能否利用文档先验，全程用同一份索引。

## Scope · 范围

基于原分差等查询时可见信号，按需开启 M 加分。关闭时零局部请求，可使用独立分及文档奖励或保持原排名。

仅在当前工作树的 `benchmarks/mldr/bon/rounds/r002/agents/A5/` 内写文件。只用分发的 explore。禁止查看验证、内部确认、跨数据集和 MLDR Test 结果，禁止读取其他候选实现或调用 GPU。公共评估器、基线、数据、主审记录及原项目代码只读。

## Ownership · 负责内容

提出低预算方案并说明关闭时实际读取代价。不得预看 local，关注 3,000 至 4,000 平均局部 token，允许说明取舍。

提交一个主候选。实现、参数、权重和测试放入 `submission/`，入口为 `method.py`。探索记录与逐查询结果放入 `artifacts/<唯一试验名>/`。记录所有尝试和失败，不能只返回最好的试验。

## Verification · 验证

对照始终开启、始终关闭、等触发率的首二分差或随机期望以及相同开关去掉文档加分。核查关闭零请求与尾部。

在仓库根目录使用项目 Python 3.11 环境。每次试验更换最后一个短名称。

```powershell
$bon = 'benchmarks/mldr/bon'
python -B -m pytest -q -p no:cacheprovider "$bon/rounds/r002/agents/A5/submission"
python -B "$bon/bon.py" trial r002 A5 v01
```

## Return · 返回

冻结开关与关闭路径，报告开关两组得失、覆盖、实际成本和证据。

按本轮 `RETURN_TEMPLATE.md` 写入自己的 `RETURN.md`，给出成功或阻塞结论、可复跑命令、路径、提交摘要和下一步。不自行晋级、合并、提交或推送。工作树保留到主 Agent 核验收件。
