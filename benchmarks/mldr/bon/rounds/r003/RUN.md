# r003 复现说明

所有命令以 Main 仓库根为起点。环境为既有 Python 3.11 与项目包，使用 MLDR train 的本地历史分数。无需重新检索或调用编码器。除共同起点 `d0f6ac0599da803b6c00ffe645f30d1184ee952d` 外，还需要本地 Best-of-N 框架、分组面板和前两轮归档。原始输入和逐问输出受 Git 忽略规则保护，单独检出代码不能复原本机的原件。

```powershell
$b = 'benchmarks/mldr/bon'
$r = "$b/rounds/r003"
$o = "$b/rounds/r002"
$py = "$env:LOCALAPPDATA/Programs/Python/Python311/python.exe"
$env:PYTHONPATH = "$HOME/Desktop/csc2508_code/data/.python-packages"
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
& $py -B "$o/review/check_archive.py"
& $py -B "$b/bon.py" status r003
```

## 建轮与交接

以下命令是首次运行记录。完成的轮次跳过建轮、分发、收件与冻结，仅做复核。使用 [本轮计划](plan.json) 和 [规则摘要](rules.json)。每席单独分支，在各自工作树根依 [任务书](ROUND.md) 操作。六个工作树仅分发 explore 和角色身份，分工不提供独立机器级访问隔离。每席的开发命令、控制与反例见 [A1](agents/A1/RETURN.md)、[A2](agents/A2/RETURN.md)、[A3](agents/A3/RETURN.md)、[A4](agents/A4/RETURN.md)、[A5](agents/A5/RETURN.md)、[A6](agents/A6/RETURN.md)。

```powershell
& $py -B "$b/bon.py" new r003 --plan "$r/plan.json"
& $py -B "$b/bon.py" baseline r003
# 每席一次，分别替换 A1 为对应席位
$a = 'A1'
$wt = "$HOME/.codex/worktrees/bon-r003-$a/csc2508_code"
git -c core.fsmonitor=false -c core.longpaths=true worktree add -q -b "codex/bon-r003-$a" $wt d0f6ac0599da803b6c00ffe645f30d1184ee952d
& $py -B "$b/bon.py" bind r003 $a $wt
# 在作者工作树中完成开发、测试、最终试验和回报后，Main 在原工作树收件
& $py -B "$b/bon.py" collect r003 $a $wt
```

## 复核次序

本轮逐问复核和封存脚本沿用第二轮的结构，改为校验第二轮身份和本轮预算。引用首轮的纯指标、输入身份和读写函数。主审在收件前运行 preflight，在检查源码后逐席运行 recheck。脚本检查已有 main-check 及其与 final 的一致性，若需再次执行提交，在未封存副本上用新名称，例如 `bon.py trial r003 A1 fresh`。不要在归档中另存变体。

```powershell
& $py -B "$r/review/replay.py" preflight
& $py -B -m pytest -q -p no:cacheprovider --tb=short "$r/review/test_round.py" "$b/rounds/r001/review/test_review.py"
& $py -B "$r/review/recheck.py" A1 A2 A3 A4 A5 A6
& $py -B "$r/review/verify_learning.py"
& $py -B "$r/review/screen.py" A1 A2 A3 A4 A5 A6
& $py -B "$r/review/recheck.py" audit
& $py -B "$r/review/replay.py" explore
& $py -B "$r/review/compare.py" explore
& $py -B "$r/review/limits.py" explore
# 只执行一次，在阅读验证结果前记录依据并锁定下列提交
# & $py -B "$b/bon.py" freeze r003 validation A1 A2 A3 A4 A5 A6 --reason 'Round three. Five source rewards on the identical r002 A4 shortlist versus B, B/2 and zero. Single fixed combination versus r002 A5 and the full-time K route. Inspect sparse regressions and paired costs. Development validation only.'
& $py -B "$b/bon.py" review r003 validation
& $py -B "$r/review/replay.py" validation
& $py -B "$r/review/compare.py" validation
& $py -B "$r/review/limits.py" validation
# 主审完成签字和归档检查后，首次封存使用 --seal
& $py -B "$r/review/check_archive.py" --seal
& $py -B "$r/review/check_archive.py"
git -c core.fsmonitor=false diff --check
git -c core.fsmonitor=false status --short
```

## 如何读结果

- [逐项复核](review/recheck.py) 验证收件摘要、官方逐问输出、独立复跑、测试和试验清单。A4 的二进制参数、折分和折外样本由 [独立重建](review/verify_learning.py) 验证，另用第二份特征实现计算带正则条件似然的梯度。学习提交中 final 为在全探索数据上拟合后回放。估计探索泛化差异时看折外记录。
- [对照与规则](review/design.py) 对 A1–A5 逐问检查 K 有序列表和加分重建的前十，对 A6 验证分支和关闭零请求。[重放](review/replay.py) 与前轮归档核对正段、来源、段内位置、计费、三份历史排名及请求，并独立以单正段的 1/log₂(1+名次) 复核公共评估。每问局部成本按相同输入签名去重，p95 取最近秩。关闭时的额外独立分按完整一步池减去十个种子计。
- [比较](review/compare.py) 使用 [批量 bootstrap](review/bootstrap.py)，固定来源顺序、种子 0、10,000 次按来源配对有放回重抽，取 2.5% 和 97.5% 分位。每个来源恰好一个问题，程序遇到重复来源会停下。优化只将同一批抽样计数复用于各列，验证时逐一对齐 15 个候选配对和 24 个公共参照配对。区间给定现有提交及固定分派概率，未校正多重选择，也未在每次抽样里重训。
- [探索复查](review/screen.py) 重算各席全台账的 nDCG、召回、首位和平均费用，检查 K 与共同对照，A6 两种随机分派对照按全开与全关的逐问分数重新计算期望。[独立公式](review/formulas.py) 将五个冻结提交重新写成评分公式，用语料原始位置反推连续区间、文首等信号，和直接读取的条件 logit 一起做逐问检查。A6 则严格核对开启和关闭分支。
- [上界](review/limits.py) 仅在评分后使用标签，计算保留 K 与同文档内排名时还能挽回多少错误。不可作为可部署方法。探索和验证分开，未调用内部确认。逐问资料保留在角色 artifacts 和 review/raw。运行记录及私有清单位于 runtime，公开清单为 [evidence.csv](review/evidence.csv)。两份清单本身不计入文件数。
