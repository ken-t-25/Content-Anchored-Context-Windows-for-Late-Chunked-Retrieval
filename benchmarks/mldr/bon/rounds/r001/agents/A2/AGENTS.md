# r001 · A2 · 学习式查询权重

本任务书面向被指派的子 Agent。主 Agent 负责独立审核和最终决策。先读仓库根目录的 `BEST_OF_N.md` 和本轮 `ROUND.md`、`DOD.md`。若工作树内的 `benchmarks/mldr/bon/ASSIGNMENT.md` 与本任务不一致，停止实验并报告绑定冲突。

## Goal · 目标

判断轻量模型能否预测每条查询应该信任局部上下文的程度。

## Scope · 范围

仅在 explore 内按来源分组拟合和交叉验证。预测输入只能用在线可见特征。首轮固定 Cos10 请求。

仅在当前工作树的 `benchmarks/mldr/bon/rounds/r001/agents/A2/` 内写文件。只用分发的 explore。禁止查看验证、内部确认、跨数据集和 MLDR Test 结果，禁止读取其他候选实现或调用 GPU。公共评估器、基线、数据、主审记录及原项目代码只读。

## Ownership · 负责内容

提供可复现的拟合脚本、折分、权重和不学习的对照。冻结推理不再拟合。

提交一个主候选。实现、参数、权重和测试放入 `submission/`，入口为 `method.py`。探索记录与逐查询结果放入 `artifacts/<唯一试验名>/`。记录所有尝试和失败，不能只返回最好的试验。

## Verification · 验证

报告折外结果与各折离散度。检查正段、来源标签、查询 ID 和拟合交叉污染，比较常量权重。

在仓库根目录使用项目 Python 3.11 环境。每次试验更换最后一个短名称。

```powershell
$bon = 'benchmarks/mldr/bon'
python -B -m pytest -q -p no:cacheprovider "$bon/rounds/r001/agents/A2/submission"
python -B "$bon/bon.py" trial r001 A2 v01
```

## Return · 返回

特征清单、分组与种子、折外结果、冻结权重摘要、模型复杂度和未见文档风险。

按本轮 `RETURN_TEMPLATE.md` 写入自己的 `RETURN.md`，给出成功或阻塞结论、可复跑命令、路径、提交摘要和下一步。不自行晋级、合并、提交或推送。工作树保留到主 Agent 核验收件。
