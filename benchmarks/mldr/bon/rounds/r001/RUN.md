# r001 · 复核指南

在本轮 Main 工作树根目录使用 Python 3.11、NumPy 2.3.3 和已有项目环境。Git 起点 `d0f6ac0599da803b6c00ffe645f30d1184ee952d`，另需工作树中现有的 Best-of-N 框架及 [公共文件指纹](rules.json)。仅 Git 起点没有这批未提交文件。不要从零重新生成已经存在的轮次。

## 环境与原始记录

```powershell
$b = 'benchmarks/mldr/bon'
$r = "$b/rounds/r001"
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
python -B "$r/review/verify_replay.py"
python -B -m pytest -q -p no:cacheprovider "$b/test_bon.py" --tb=short
python -B "$b/bon.py" status r001
```

使用已有项目依赖目录作为 PYTHONPATH。公共分组锁在 [split-v1.json](../../split-v1.json)。原始数据为 MLDR train，沿用 `results/research-integration/mldr-neighbor-validation-20261218` 下的预计算相似度及 `mldr-development/data-index.json` 的来源映射。分组输入在本机 `$b/private/`，构造和摘要见 [panel.py](../../panel.py)。核对成员摘要只读 ID 与分组，历史准确性对比限探索集。导入 torch 用于载入项目指标模块，本轮没有调用模型、生成向量或重跑全库检索。

## 工作树与回收

以下描述首次执行过程。六个工作树已存在，重新检查归档时跳过创建和绑定。原始分发凭据、各席收件摘要在本地 `runtime/`。所有作者均使用自己的工作树，只有 explore 被分发。执行中先派发 A2、A1、A4，再随空位派发 A3、A5、A6。每席具体试验、失败记录和命令均在下方回报中。

[A1](agents/A1/RETURN.md) · [A2](agents/A2/RETURN.md) · [A3](agents/A3/RETURN.md) · [A4](agents/A4/RETURN.md) · [A5](agents/A5/RETURN.md) · [A6](agents/A6/RETURN.md)

```powershell
# 对每席执行，示例为 A1。创建与收件均在 Main 操作。
$a = 'A1'
$wt = "$HOME/.codex/worktrees/bon-r001-$a/csc2508_code"
git -c core.fsmonitor=false -c core.longpaths=true worktree add -q -b "codex/bon-r001-$a" $wt d0f6ac0599da803b6c00ffe645f30d1184ee952d
python -B "$b/bon.py" bind r001 $a $wt
# 作者在其工作树根目录执行本席 RETURN 中的脚本、测试和 trial r001 <角色> final
# Main 核查范围、收件、阅读实现与测试后才执行重放
python -B "$b/bon.py" collect r001 $a $wt
python -B "$r/review/recheck.py" $a
```

A2 的 `weights.bin` 在本地，缺少时按其 RETURN 中的 fit.py 命令在相同环境重建，用冻结摘要验收。Main 用 `fit.py main-refit` 和 `fit.py main-refit2` 再拟合检查，均未覆盖原权重。第一次管道只取两行，标准输出提前关闭。四份产物已写完且逐字节匹配。再次完整执行也通过比对。不要重复使用已存在的试验名。

## 在完整的 Main 归档核验

```powershell
python -B "$r/review/recheck.py" A1 A2 A3 A4 A5 A6
python -B "$r/review/trials.py"
python -B "$r/review/audit_replays.py" explore A1 A2 A3 A4 A5 A6
python -B -m pytest -q -p no:cacheprovider "$r/review/test_review.py" --tb=short
# 只有第一次冻结时执行 freeze。理由原文见 review/validation-slate.json
# python -B "$b/bon.py" freeze r001 validation A1 A2 A3 A4 A5 A6 --reason <已记录的理由>
python -B "$b/bon.py" review r001 validation
python -B "$r/review/contrasts.py"
python -B "$r/review/mechanisms.py"
python -B "$r/review/archive.py"
```

recheck 独立运行各席 pytest，用公共 trial 产生每席的 main-check，已存在时核验归档。需要再次从源码重放可用全新标签运行 `bon.py trial r001 A1 fresh-a1`，逐查询摘要应与 final 一致。审计脚本需要本地收件凭据和原始重放。review 使用已冻结的同一份名单，完整结果已存在时仅检查并复用。所有轮内脚本都不需要 confirmation。工作树路径和原始明细不随 Git 同步。

archive.py 仅供本轮原始 Main 目录使用。它生成或比对 [可共享文件清单](review/evidence.csv) 和本地 `runtime/inventory.csv`，后者覆盖权重、逐查询记录、工作树凭据及测试日志。两份清单自身不计入。校验原件时应先比对清单，若增加新标签试验应使用副本，避免改变原件文件集合。

## 执行记录

| 环节 | Main 实际复核 |
|---|---|
| 分发 | 六个独立工作树绑定相同提交与规则。首次 A2 写入受沙箱限制，按授权绑定成功。延迟返回的 A4、A6 重复绑定被干净工作树检查拒绝，原绑定摘要和文件未改。收件检查全部通过 |
| 初始参照 | 对照原归档 17,584 个探索 nDCG 值，全部精确一致。框架 6 项测试通过，测试中使用临时合成数据检查权限和冻结流程 |
| 候选 | A1 至 A6 各自 pytest 为 5、7、5、4、6、3 项，共 30 项通过。独立重放验证 26,376 条探索记录，与作者 final 的逐查询摘要和整份指标一致。A2 另核对五折预测与模型文件 |
| 统一验证 | Main 检查 8,790 条冻结验证输出及四个参照。审核覆盖前十唯一性、请求合法性、来源和查询顺序、输入签名去重、单正段公式和配对差。检查 219,987 个段的来源与文档内次序。共 45 对，其中 39 对与公共评估器交叉核对，其余 6 对为补充的参照之间比较 |
| 诊断 | [审计单测](review/test_review.py) 4 项通过，覆盖排名与成本、错误拒绝、差值分解和预算插值。按来源重复抽样不改变原标签 |

## 证据口径

- 每条查询恰有一个原生正段，前十内排在第 r 名时，nDCG@10 为 1/log₂(1+r)，否则为 0。独立审计重新计算这条公式，公共结果仍使用项目指标。首位、前十进出与胜负均按查询配对。贡献分解中，共同命中的名次变化、单侧命中的进出差值均除以全组查询数，两项相加等于总体差。
- 逐查询输入成本按实际请求目标的输入签名去重，包含特殊 token。无跨查询缓存。统一 p95 用最近秩法，个别作者描述性表格采用线性插值，最终比较以 Main 表为准。未测延迟不用零填充。
- validation 按来源有放回配对重抽 10,000 次，NumPy default_rng 种子 0，取 2.5% 和 97.5% 分位数。各来源在当前面板各一问。所有区间仅描述本次样本波动，未校正多重筛选。预算混合给出随机规则的期望分数，固定本批观察到的混合比例后计算区间，未包含重新校准或上线随机性的波动。
- 逐条记录位于各席 `artifacts/` 和 `review/raw/`。校验以解压后 JSONL 摘要为准。摘要、对照、次级诊断均在 `review/`。任何改法进新轮，保留本轮原始提交与签字。
