# 第五轮复现与证据位置

在 Main 仓库根目录运行，Windows PowerShell，Python 3.11，使用原有项目包。共同起点为 `d0f6ac0599da803b6c00ffe645f30d1184ee952d`。也需要本机未提交的 Best-of-N 框架、分组面板和前四轮归档。Git 不包含原始数据、模型参数和逐问结果，单独检出代码不能还原本机所有证据。所有计算离线，没有编码或检索。下列为实际使用的命令形式。已完成的轮次跳过建轮、分发、收件、冻结及封存。

```powershell
$b = 'benchmarks/mldr/bon'
$r = "$b/rounds/r005"
$o = "$b/rounds/r004"
$python = "$env:LOCALAPPDATA/Programs/Python/Python311/python.exe"
$env:PYTHONPATH = "$HOME/Desktop/csc2508_code/data/.python-packages"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:PYTHONUTF8 = '1'
& $python -B "$b/rounds/r002/review/check_archive.py"
& $python -B "$b/rounds/r003/review/check_archive.py"
& $python -B "$o/review/check_archive.py"
& $python -B "$b/bon.py" status r005
```

## 交接

以 [计划](plan.json) 和 [任务书](ROUND.md) 为准。Main 在每个独立工作树上执行绑定。分发隔离是职责与文件范围隔离，六席在同一台机器上。交接示例如下，每席替换编号。代理收到的版本只包含探索私有输入和身份。各自方法的命令、测试、台账和失败记录见 [A1](agents/A1/RETURN.md)、[A2](agents/A2/RETURN.md)、[A3](agents/A3/RETURN.md)、[A4](agents/A4/RETURN.md)、[A5](agents/A5/RETURN.md)、[A6](agents/A6/RETURN.md)。

```powershell
# 仅新轮目录只有 plan.json 时执行
& $python -B "$b/bon.py" new r005 --plan "$r/plan.json"
& $python -B "$b/bon.py" baseline r005
$a = 'A1'
$wt = "$HOME/.codex/worktrees/bon-r005-$a/csc2508_code"
git -c core.fsmonitor=false -c core.longpaths=true worktree add -q -b "codex/bon-r005-$a" $wt d0f6ac0599da803b6c00ffe645f30d1184ee952d
& $python -B "$b/bon.py" bind r005 $a $wt
# 每席在自己的工作树完成实验、正式 trial 与回报后，Main 运行
& $python -B "$b/bon.py" collect r005 $a $wt
```

## 主审

预检在收到提交前完成。重放由 [recheck.py](review/recheck.py) 逐席调用 pytest 和框架的 main-check 试验，按未压缩的逐问记录对比 SHA-256。已有 main-check 时直接复查摘要。额外复跑请在独立副本用新的试验名，避免变动归档。[台账复核](review/screen.py) 从每个设置的原始十段排名重新独立计分并比对全精度均值，主提交同时核对请求与官方排名。

```powershell
& $python -B "$r/review/replay.py" preflight
& $python -B "$r/review/headroom.py" preflight
& $python -B -m pytest -q -p no:cacheprovider --tb=short "$r/review/test_round.py" "$b/rounds/r001/review/test_review.py" "$r/review/test_headroom.py" "$r/review/test_strata.py" "$r/review/test_protection.py"
& $python -B -m pytest -q -p no:cacheprovider --tb=short "$b/test_bon.py" -k 'not handoff'
& $python -B "$r/review/recheck.py" A1 A2 A3 A4 A5 A6
& $python -B "$r/review/screen.py" A1 A2 A3 A4 A5 A6
& $python -B "$r/review/verify_learning.py"
& $python -B "$r/review/handoffs.py"
& $python -B "$r/review/recheck.py" audit
& $python -B "$r/review/replay.py" explore
& $python -B "$r/review/compare.py" explore
& $python -B "$r/review/headroom.py" explore
& $python -B "$r/review/strata.py" explore
& $python -B "$r/review/protection.py" explore
# 签署验证名单后仅执行一次
# & $python -B "$b/bon.py" freeze r005 validation A1 A2 A3 A4 A5 A6 --reason 'Round five. Protect body ranking in the same H source slots and test a single gated r004 A3 compared with r004 A6 and always-on A3. Same K and development validation only.'
& $python -B "$b/bon.py" review r005 validation
& $python -B "$r/review/replay.py" validation
& $python -B "$r/review/compare.py" validation
& $python -B "$r/review/headroom.py" validation
& $python -B "$r/review/strata.py" validation
& $python -B "$r/review/protection.py" validation
# 事后诊断，仅统计现有排名的交集
& $python -B -m pytest -q -p no:cacheprovider --tb=short "$r/review/test_disagreements.py"
& $python -B "$r/review/disagreements.py"
# 签字后首次封存才使用 --seal
& $python -B "$r/review/check_archive.py" --seal
& $python -B "$r/review/check_archive.py"
& $python -B "$b/bon.py" status r005
git -c core.fsmonitor=false diff --check
git -c core.fsmonitor=false status --short
```

各席候选均核对共同参照、前十来源位置和全部 K。主审对 A1 使用 [独立拟合](review/verify_learning.py) 只根据两列分数重建特征，并对照原七特征模型的五折划分，逐一核对训练组、留出组与实际拟合组。使用带遮罩的矩阵重写损失、梯度和 Hessian，比较标准化权重及所有排名。折外比较采用每个来源未参与的冻结折模型，全量拟合后的探索重放只作样本内检查。

[逐项公式检查](review/formulas.py) 用独立写法重算本轮排序，与所有冻结前十逐问核对。为追踪上一轮失败原因，按第三轮 K100 复原互斥类别并核对人数，再区分 H 的文档位置能挽回的部分。按实际首位变化分开统计移入文首、移出文首及正文互换。[保护统计](review/protection.py) 同时核对原方法已取得的首位、避免的损失、新获得的首位以及新增损失。任何方法成功的并集只用于评估互补性。探索阶段在保护统计中均用折外学习结果。

## 计算口径

- [重放](review/replay.py) 复用首轮指标复核和语料目录函数、第三轮冻结控制与第四轮归档，[本轮排序检查](review/design.py) 使用完整 K 验证逐来源回填。检查归档的查询、标签、来源、顺序、段落身份、邻接关系和请求。单正段以 1/log₂(1+名次) 复核前十 nDCG，未命中为零。局部 token 仅按每问各输入签名计一次，p95 最近秩。
- [配对分析](review/compare.py) 使用 [同批抽样](review/bootstrap.py) 复核统一评估器。每个来源仅一问，发现重复来源即停止。固定来源顺序和种子 0，10,000 次有放回抽样取 2.5% 与 97.5% 分位。未重训模型，未对多重比较或重复验证校正。随机开关只计算给定触发概率下的期望，未模拟一次随机分配的波动。
- [可达性](review/headroom.py) 只在排序完成后使用标签。对同文档的每个竞争段，求使标注段排名更靠前的独立分权重区间，再求交集。使用已存分数的精确有理表示，按语料顺序区分等号。允许每问用不同权重，是诊断上界。真实方法不允许用标签选权重。
- [文首占比分析](review/strata.py) 以正段位置分组，复用同一对策略的预测，每组内独立按来源抽样。对正段位于文首的比例做 25%、50%、75% 的假设加权，报告组内均值不变时的敏感性。A1 和原七特征 T 在探索阶段使用折外预测。
- [A5 换位审计](review/disagreements.py) 为看到验证结果后的解释性检查。仅核对已保存的首位变化、原生位置、触发开关和上一轮方法的重叠。只在首位命中改变的来源上计算等概率双侧精确符号检验，探索 T 取折外。此检验不能消除事后筛选风险。首次启动时主程序缺少轮次目录导入，补齐后重跑诊断，不影响任何冻结提交及正式计算。
- 另运行五项 [公共合成测试](../../test_bon.py)，排除创建临时仓库的 handoff 用例。本轮交接通过 [实际六个工作树](review/worktrees.csv) 检查，核对任务书、分支、私有输入、逐件摘要与 Git 状态。原树保留时可重跑。工作树回收后可用归档清单核验原记录。
- 逐问明细在各席 artifacts 和 review/raw 内，私有清单在 runtime/inventory.csv。可公开文件列在 [证据清单](review/evidence.csv)，这两份清单不计入归档数量。
