# r002 · 复现与数据边界

从本轮 Main 工作树根目录运行，使用已有的 Python 3.11 项目环境。当前提交 `d0f6ac0599da803b6c00ffe645f30d1184ee952d` 还需要本地 Best-of-N 框架和首轮归档。公共评估器指纹见 [rules.json](rules.json)，首轮代码与报告指纹见 [previous.json](review/previous.json)。

## 数据和环境

本轮只使用上轮已保存的 MLDR train 分数。共享 [来源分组](../../split-v1.json) 为 4,396 条 explore、1,465 条 validation 和 1,465 条 confirmation。各来源各一问。使用相同的单正段标签，219,987 个原生段，独立检索前十和同源左右邻段。沿用 Jina 的历史局部窗口分数、目标段池化及 1,024 token 上限。CPU 只做重放、排序和统计。本轮没有触发确认集、MLDR Test、编码器或 GPU 作业。

```powershell
$b = 'benchmarks/mldr/bon'
$r = "$b/rounds/r002"
$old = "$b/rounds/r001"
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:PYTHONPATH = "$HOME/Desktop/csc2508_code/data/.python-packages"
$py = "$env:LOCALAPPDATA/Programs/Python/Python311/python.exe"
& $py -B "$old/review/archive.py"
& $py -B "$old/review/verify_replay.py"
& $py -B "$b/bon.py" status r002
```

## 首次建轮与分发

以下是创建时的记录。在已完成的工作树跳过本节。保留 [plan.json](plan.json) 与对应的 [任务说明](ROUND.md)。每个作者使用独立分支与工作树。Main 在收件前不允许作者提交或切分支。先派 A1、A2、A3，空位释放后派 A4、A5、A6。工作树只分发了 explore，私有目录另有 worker 身份文件。工作树共享同一台机器和 Git 数据库，文件分发限制依赖各参与者遵守约定。

```powershell
& $py -B "$b/bon.py" new r002 --plan "$r/plan.json"
& $py -B "$b/bon.py" baseline r002
# 以 A1 为例。其余席位分别换成 A2 至 A6
$a = 'A1'
$wt = "$HOME/.codex/worktrees/bon-r002-$a/csc2508_code"
git -c core.fsmonitor=false -c core.longpaths=true worktree add -q -b "codex/bon-r002-$a" $wt d0f6ac0599da803b6c00ffe645f30d1184ee952d
& $py -B "$b/bon.py" bind r002 $a $wt
# 作者在所属工作树完成本席试验，Main 在原工作树回收
& $py -B "$b/bon.py" collect r002 $a $wt
```

各席独立实现和复现实验命令见 [A1](agents/A1/RETURN.md)、[A2](agents/A2/RETURN.md)、[A3](agents/A3/RETURN.md)、[A4](agents/A4/RETURN.md)、[A5](agents/A5/RETURN.md)、[A6](agents/A6/RETURN.md)。官方重放统一使用 final，Main 使用 main-check。试验名只写一次。在副本上另开标签复算，不向已封存目录追加试验。

## Main 审核与重放

```powershell
& $py -B "$r/review/analysis.py" preflight
& $py -B -m pytest -q -p no:cacheprovider --tb=short "$r/review/test_round.py" "$old/review/test_review.py"
& $py -B "$r/review/recheck.py" A1 A2 A3 A4 A5 A6
& $py -B "$r/review/recheck.py" audit
& $py -B "$r/review/analysis.py" explore
# 首次验证前依据 DECISION.md 固定六份提交。已有名单时跳过 freeze
# & $py -B "$b/bon.py" freeze r002 validation A1 A2 A3 A4 A5 A6 --reason 'Round two. Main independently reproduced six mechanisms. Primary comparison is the margin pool with versus without the fixed document bonus. Compare cost, coverage and the full-pool reference. Keep the negative interventions. No confirmation.'
& $py -B "$b/bon.py" review r002 validation
& $py -B "$r/review/analysis.py" validation
& $py -B "$r/review/diagnose.py"
& $py -B "$r/review/pathways.py"
& $py -B "$r/review/costs.py"
# Main 完成报告和验收后首次使用 --seal，已封存的目录直接校验
& $py -B "$r/review/check_archive.py" --seal
& $py -B "$r/review/check_archive.py"
git -c core.fsmonitor=false status --short
git -c core.fsmonitor=false diff --check
```

- [收件复核](review/recheck.py) 检查分发摘要、候选测试、官方与 Main 的指标文件及解压后逐查询摘要，包括请求、前十和身份。已存在的 main-check 只核验。要从实现重新计算可另用 `bon.py trial r002 A1 fresh`。公共 review 复用已存在并通过校验的冻结结果。验证不能用于本轮再次改参数。
- [对照定义](review/pools.py) 与各席独立实现。Main 对齐首轮 A4 与 A5 的逐查询排名和请求，A3 为低成本参照。首轮 A2 冻结权重与五折权重的组合只作探索诊断。审计脚本直接引用 r001 中的指标复算、命中分解和文档 ID 检查函数，未改动旧文件。
- [比较脚本](review/analysis.py) 复用公共评估器和首轮计分检查。原生标注未出现在前十时得零，出现时以 1/log₂(1+名次) 交叉核对官方 nDCG。相同输入签名只在单问内去重。p95 取最近秩，部分作者自行报告的线性插值可能略有差异。raw 对照零局部请求，仍需独立索引读取和额外候选打分。
- 以来源为单位配对重抽 10,000 次，NumPy 种子 0，取 2.5% 和 97.5% 分位。交互项为窄池的加分增量减去全池的加分增量，在每问先作差再重抽。区间描述给定提交下的样本波动，未校正参数和候选筛选。因复用上轮验证来源，本轮结论仍限于开发比较。
- [未命中分解](review/diagnose.py) 在两份主审逐问表出现后运行。[选择和开关](review/pathways.py) 统计双方有无请求标注段、开关分组和逐问得失。[额外成本](review/costs.py) 回查两个已授权分组的原始输入，额外独立分计为全部一步候选减去十个种子。该脚本的 A4 与 C3、同请求去加分以及 A5 的子群细分为事后解释，未改动候选。只有预先冻结的六项通过公共验证接口。
- 审计复现 35 项候选测试，主审合计 10 项测试，含原首轮 4 项及本轮 6 项。两项分解与成本测试在验证后补充。验证原件在 [validation.json](review/validation.json)，候选两两配对见 [validation-pairs.json](review/validation-pairs.json)，另存与自建对照的 [完整比较](review/validation-pairs.csv)。自建对照中的 full 与 cos10、C3 与 cos3、A1 与 M+B 各为同一方法，不能当成独立证据。
- 本轮证据按 [共享清单](review/evidence.csv) 和私有的 `runtime/inventory.csv` 核验，两份索引自身不列入。运行凭据留在 `runtime/`，作者逐查询资料在各席 `artifacts/`，Main 逐查询证据在 `review/raw/`。这些私有资料及上轮私有数据需随完整本地归档保留，单独 Git 检出无法复原全部原件。
