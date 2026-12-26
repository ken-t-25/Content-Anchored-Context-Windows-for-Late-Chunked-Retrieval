# r003 · A4 · 轻量级学习文档奖励

本任务书面向被指派的子 Agent。主 Agent 负责独立审核和最终决策。先读仓库根目录的 `BEST_OF_N.md` 和本轮 `ROUND.md`、`DOD.md`。若工作树内的 `benchmarks/mldr/bon/ASSIGNMENT.md` 与本任务不一致，停止实验并报告绑定冲突。

## Goal · 目标

在现有分数上学习根据证据改变奖励，判断能否超过无需拟合的方法。

## Scope · 范围

固定 K，限小型 CPU 统计模型，禁止 ID 和文本记忆。禁止新编码。

仅在当前工作树的 `benchmarks/mldr/bon/rounds/r003/agents/A4/` 内写文件。只用分发的 explore。禁止查看验证、内部确认、跨数据集和 MLDR Test 结果，禁止读取其他候选实现或调用 GPU。公共评估器、基线、数据、主审记录及原项目代码只读。

## Ownership · 负责内容

在 explore 内按来源做五折折外评估，预处理和调参仅在训练折完成。可预定一组超参。折外和全量拟合分开存证。权重写 submission 下 .bin，加载以 __file__ 定位。

提交一个主候选。实现、参数、权重和测试放入 `submission/`，入口为 `method.py`。探索记录与逐查询结果放入 `artifacts/<唯一试验名>/`。记录所有尝试和失败，不能只返回最好的试验。

## Verification · 验证

重现每折未参与训练，保存折分和可确定复跑的命令。对照三项，报告折间稳定性，记录实际参数量、额外资源。

在仓库根目录使用项目 Python 3.11 环境。每次试验更换最后一个短名称。

```powershell
$bon = 'benchmarks/mldr/bon'
python -B -m pytest -q -p no:cacheprovider "$bon/rounds/r003/agents/A4/submission"
python -B "$bon/bon.py" trial r003 A4 v01
```

## Return · 返回

一个全 explore 拟合的冻结版本，独立折外证据和参数复现脚本。

按本轮 `RETURN_TEMPLATE.md` 写入自己的 `RETURN.md`，给出成功或阻塞结论、可复跑命令、路径、提交摘要和下一步。不自行晋级、合并、提交或推送。工作树保留到主 Agent 核验收件。
