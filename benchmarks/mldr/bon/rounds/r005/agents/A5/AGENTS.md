# r005 · A5 · 探索新的非位置证据

本任务书面向被指派的子 Agent。主 Agent 负责独立审核和最终决策。先读仓库根目录的 `BEST_OF_N.md` 和本轮 `ROUND.md`、`DOD.md`。若工作树内的 `benchmarks/mldr/bon/ASSIGNMENT.md` 与本任务不一致，停止实验并报告绑定冲突。

## Goal · 目标

寻找不依赖位置和边界、能超出非负 D/L 混合的证据，尤其改善正文。

## Scope · 范围

不使用开头、结尾、绝对或相对位置、方向及窗口长度代理，允许分布、候选结构、可见查询与分数等非位置机制。

仅在当前工作树的 `benchmarks/mldr/bon/rounds/r005/agents/A5/` 内写文件。只用分发的 explore。禁止查看验证、内部确认、跨数据集和 MLDR Test 结果，禁止读取其他候选实现或调用 GPU。公共评估器、基线、数据、主审记录及原项目代码只读。

## Ownership · 负责内容

独立提出假设与反例，优先检验是否真的能识别 D 与 L 同时排错的情况。

提交一个主候选。实现、参数、权重和测试放入 `submission/`，入口为 `method.py`。探索记录与逐查询结果放入 `artifacts/<唯一试验名>/`。记录所有尝试和失败，不能只返回最好的试验。

## Verification · 验证

按竞争强弱、首位保护、文首正文和困难子集验证，诚实记录无收益。

在仓库根目录使用项目 Python 3.11 环境。每次试验更换最后一个短名称。

```powershell
$bon = 'benchmarks/mldr/bon'
python -B -m pytest -q -p no:cacheprovider "$bon/rounds/r005/agents/A5/submission"
python -B "$bon/bon.py" trial r005 A5 v01
```

## Return · 返回

一个新机制及是否值得继续的证据。

按本轮 `RETURN_TEMPLATE.md` 写入自己的 `RETURN.md`，给出成功或阻塞结论、可复跑命令、路径、提交摘要和下一步。不自行晋级、合并、提交或推送。工作树保留到主 Agent 核验收件。
