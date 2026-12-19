# r004 · A4 · 学习文档内部排序

本任务书面向被指派的子 Agent。主 Agent 负责独立审核和最终决策。先读仓库根目录的 `BEST_OF_N.md` 和本轮 `ROUND.md`、`DOD.md`。若工作树内的 `benchmarks/mldr/bon/ASSIGNMENT.md` 与本任务不一致，停止实验并报告绑定冲突。

## Goal · 目标

小型统计模型能否学到不同于固定权重的内部排序？

## Scope · 范围

仅限小型 CPU 统计拟合，不得用文档 ID、查询记忆或文本编码。

仅在当前工作树的 `benchmarks/mldr/bon/rounds/r004/agents/A4/` 内写文件。只用分发的 explore。禁止查看验证、内部确认、跨数据集和 MLDR Test 结果，禁止读取其他候选实现或调用 GPU。公共评估器、基线、数据、主审记录及原项目代码只读。

## Ownership · 负责内容

主模型预定一种规格。探索组按 5 个来源折做严格折外预估，训练折内完成所有标准化。保留每折身份和参数、全量冻结参数、命令与参数摘要。

提交一个主候选。实现、参数、权重和测试放入 `submission/`，入口为 `method.py`。探索记录与逐查询结果放入 `artifacts/<唯一试验名>/`。记录所有尝试和失败，不能只返回最好的试验。

## Verification · 验证

全问评分，包括无正段可拟合的问题。可重跑，单线程。台账中折外记录命名 OOF，kind 为 oof。

在仓库根目录使用项目 Python 3.11 环境。每次试验更换最后一个短名称。

```powershell
$bon = 'benchmarks/mldr/bon'
python -B -m pytest -q -p no:cacheprovider "$bon/rounds/r004/agents/A4/submission"
python -B "$bon/bon.py" trial r004 A4 v01
```

## Return · 返回

交一个全量冻结提交、折外证据、特征及损失说明和确定性复现脚本。

按本轮 `RETURN_TEMPLATE.md` 写入自己的 `RETURN.md`，给出成功或阻塞结论、可复跑命令、路径、提交摘要和下一步。不自行晋级、合并、提交或推送。工作树保留到主 Agent 核验收件。
