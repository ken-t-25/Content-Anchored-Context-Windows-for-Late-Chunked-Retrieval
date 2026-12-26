# r001 · A4 · 文档结构与相邻关系

本任务书面向被指派的子 Agent。主 Agent 负责独立审核和最终决策。先读仓库根目录的 `BEST_OF_N.md` 和本轮 `ROUND.md`、`DOD.md`。若工作树内的 `benchmarks/mldr/bon/ASSIGNMENT.md` 与本任务不一致，停止实验并报告绑定冲突。

## Goal · 目标

判断同一文档内的方向、连续命中或多种子支持是否有额外价值。

## Scope · 范围

只用候选自身的稳定 ID、文档内顺序、邻接关系和已付费分数。不得使用正确来源信息或构造未保存的单侧分数。

仅在当前工作树的 `benchmarks/mldr/bon/rounds/r001/agents/A4/` 内写文件。只用分发的 explore。禁止查看验证、内部确认、跨数据集和 MLDR Test 结果，禁止读取其他候选实现或调用 GPU。公共评估器、基线、数据、主审记录及原项目代码只读。

## Ownership · 负责内容

实现一个利用结构的排序规则，设计去掉该结构信号且保持预算一致的对照。

提交一个主候选。实现、参数、权重和测试放入 `submission/`，入口为 `method.py`。探索记录与逐查询结果放入 `artifacts/<唯一试验名>/`。记录所有尝试和失败，不能只返回最好的试验。

## Verification · 验证

检查首尾段、重复覆盖、同文档多种子和跨文档边界。按重叠程度列出收益与失败。

在仓库根目录使用项目 Python 3.11 环境。每次试验更换最后一个短名称。

```powershell
$bon = 'benchmarks/mldr/bon'
python -B -m pytest -q -p no:cacheprovider "$bon/rounds/r001/agents/A4/submission"
python -B "$bon/bon.py" trial r001 A4 v01
```

## Return · 返回

使用的结构信号、同预算消融、方向性假设、边界测试与反例。

按本轮 `RETURN_TEMPLATE.md` 写入自己的 `RETURN.md`，给出成功或阻塞结论、可复跑命令、路径、提交摘要和下一步。不自行晋级、合并、提交或推送。工作树保留到主 Agent 核验收件。
