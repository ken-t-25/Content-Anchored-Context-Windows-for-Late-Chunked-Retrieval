# r001 · A3 · 是否触发上下文

本任务书面向被指派的子 Agent。主 Agent 负责独立审核和最终决策。先读仓库根目录的 `BEST_OF_N.md` 和本轮 `ROUND.md`、`DOD.md`。若工作树内的 `benchmarks/mldr/bon/ASSIGNMENT.md` 与本任务不一致，停止实验并报告绑定冲突。

## Goal · 目标

识别无需额外局部编码的查询。

## Scope · 范围

只做开关决策。关闭时原样返回 Independent，开启时执行固定 Cos3。决策时不可访问局部分数。

仅在当前工作树的 `benchmarks/mldr/bon/rounds/r001/agents/A3/` 内写文件。只用分发的 explore。禁止查看验证、内部确认、跨数据集和 MLDR Test 结果，禁止读取其他候选实现或调用 GPU。公共评估器、基线、数据、主审记录及原项目代码只读。

## Ownership · 负责内容

给出触发信号和选择逻辑，解释与既有前两名分差门控的区别。

提交一个主候选。实现、参数、权重和测试放入 `submission/`，入口为 `method.py`。探索记录与逐查询结果放入 `artifacts/<唯一试验名>/`。记录所有尝试和失败，不能只返回最好的试验。

## Verification · 验证

对照永远开启、永远关闭和相同触发率的简单规则。验证关闭时零请求，报告误开、漏开和覆盖率。

在仓库根目录使用项目 Python 3.11 环境。每次试验更换最后一个短名称。

```powershell
$bon = 'benchmarks/mldr/bon'
python -B -m pytest -q -p no:cacheprovider "$bon/rounds/r001/agents/A3/submission"
python -B "$bon/bon.py" trial r001 A3 v01
```

## Return · 返回

触发率、开关两组收益、错失的可救回查询、平均和尾部窗口数。

按本轮 `RETURN_TEMPLATE.md` 写入自己的 `RETURN.md`，给出成功或阻塞结论、可复跑命令、路径、提交摘要和下一步。不自行晋级、合并、提交或推送。工作树保留到主 Agent 核验收件。
