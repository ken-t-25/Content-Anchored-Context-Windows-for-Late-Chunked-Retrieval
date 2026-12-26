# r005 · A1 · 剥离位置与结构代理的学习排序

本任务书面向被指派的子 Agent。主 Agent 负责独立审核和最终决策。先读仓库根目录的 `BEST_OF_N.md` 和本轮 `ROUND.md`、`DOD.md`。若工作树内的 `benchmarks/mldr/bon/ASSIGNMENT.md` 与本任务不一致，停止实验并报告绑定冲突。

## Goal · 目标

在和第四轮相同的条件似然目标下，仅靠两种相似度能学到多少？

## Scope · 范围

在同文档排序中只用原值 D、L 两个特征。禁止使用位置、输入长度、种子标记、邻接、ID 及其他代理特征。固定请求和文档位置仍按 H。

仅在当前工作树的 `benchmarks/mldr/bon/rounds/r005/agents/A1/` 内写文件。只用分发的 explore。禁止查看验证、内部确认、跨数据集和 MLDR Test 结果，禁止读取其他候选实现或调用 GPU。公共评估器、基线、数据、主审记录及原项目代码只读。

## Ownership · 负责内容

唯一规格。按 SHA256("r004/A4/0/"+source) 升序的零起始序号模 5 分折。正段在 K 且同源有多个 K 内段时，每问贡献一个同文档条件 softmax 组。组内去均值后以训练段中心化均方根归一。平均负对数似然加 0.005 倍标准化系数平方和。梯度上限 1e-8，固定单线程。

提交一个主候选。实现、参数、权重和测试放入 `submission/`，入口为 `method.py`。探索记录与逐查询结果放入 `artifacts/<唯一试验名>/`。记录所有尝试和失败，不能只返回最好的试验。

## Verification · 验证

折外名 OOF、kind=oof，检查每折身份，留出与全量均计所有问题。存五折与全量身份、参数、拟合脚本。冻结权重文件 submission/weights.bin 用 UTF-8 JSON，weights 字段给出按 D、L 排列的两个原始尺度系数。

在仓库根目录使用项目 Python 3.11 环境。每次试验更换最后一个短名称。

```powershell
$bon = 'benchmarks/mldr/bon'
python -B -m pytest -q -p no:cacheprovider "$bon/rounds/r005/agents/A1/submission"
python -B "$bon/bon.py" trial r005 A1 v01
```

## Return · 返回

一份全量冻结模型、五折折外证据及模型是否退化为固定权重的分析。

按本轮 `RETURN_TEMPLATE.md` 写入自己的 `RETURN.md`，给出成功或阻塞结论、可复跑命令、路径、提交摘要和下一步。不自行晋级、合并、提交或推送。工作树保留到主 Agent 核验收件。
