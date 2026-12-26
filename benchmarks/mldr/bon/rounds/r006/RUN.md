# Phase 1 终选复核

本目录 r006 是 Best-of-N 终选归档。三个候选由 Main 从历史轮次原样登记。候选目录下的 RETURN.md 和探索脚本保留原轮次、原编号及当时的执行说明。探索记录请回到 [第四轮](../r004/DECISION.md) 和 [第五轮](../r005/DECISION.md) 查阅。本轮没有开发新候选。无网络、模型编码、重新检索或新 GPU 计时。

## 环境和输入

从项目根目录运行，Python 3.11，使用已有项目包。基于 d0f6ac0599da803b6c00ffe645f30d1184ee952d 的本地工作树，另需 Best-of-N 代码、轮次数据及本地历史归档。精确评价代码与分组锁见 [规则](rules.json)、[源版本](review/origins.json) 和 [分组](../../split-v1.json)。Git 不包含冻结二进制权重、原始排名和私有输入。公开文件仅提供聚合证据及其复核方式。

```powershell
$b = 'benchmarks/mldr/bon'
$r = "$b/rounds/r006"
$python = "$env:LOCALAPPDATA/Programs/Python/Python311/python.exe"
$env:PYTHONPATH = "$HOME/Desktop/csc2508_code/data/.python-packages"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
```

## 查看和校验已经完成的结果

以下命令不运行任何候选方法，使用本地现有记录。最后两个 audit 命令按已存的排名与请求独立复算指标，逐问复核公式与排序，并核对生成的聚合文件。它们不调用统一评估器的 review 接口。已归档时同名文件只允许校验一致。保留原运行环境和包版本以便逐字节检查。

```powershell
& $python -B "$b/bon.py" status r006
& $python -B "$r/review/check_archive.py"
& $python -B "$r/review/finalists.py" verify
& $python -B -m pytest -q -p no:cacheprovider --tb=short "$r/review/test_final.py"
& $python -B "$r/review/audit.py" validation
& $python -B "$r/review/audit.py" confirmation
```

## 首次执行留档

以下仅记录实验历史。确认机会使用后不可重复执行或新建其他轮次重新确认。

1. 检查主工作树、历史验证与确认记录，对 r002 至 r005 依次运行各轮 review/check_archive.py 覆盖前五轮。只在新目录暂存计划，然后由统一程序生成轮次。Main 将任务书调整为终选登记，记录冻结前决策。
2. [登记工具](review/finalists.py) 校对原提交及原验证名单，原样复制三组源码、配置、测试、权重、回报。仅复制 A6 原回报直接链接的五个私有附件，供本地查证。测试分进程运行，结果在 review/raw/tests。先对同一名单重放原验证，必须与原始逐问摘要一致。

```powershell
# 历史记录，留作审计
# & $python -B "$b/bon.py" new r006 --plan "$r/plan.json"
# & $python -B "$r/review/finalists.py" stage
# & $python -B "$r/review/finalists.py" tests
# & $python -B "$b/bon.py" freeze r006 validation A3 A4 A6 --reason 'Phase 1. End the search. Reproduce frozen r004 A3, r004 A4 and r005 A6 exactly on validation before single-use confirmation. No tuning.'
# & $python -B "$b/bon.py" review r006 validation
# & $python -B "$r/review/finalists.py" verify
# & $python -B "$r/review/audit.py" validation
```

3. 核实此前未用确认机会，锁定 [预先决策](PREREGISTERED.md)。唯一主要比较为 r005 A6 减 Independent 的平均段级 nDCG@10，两个其他方法不替换主候选。一次性执行命令如下。

```powershell
# Copy-Item -LiteralPath "$r/DECISION.md" -Destination "$r/PREREGISTERED.md"
# & $python -B "$b/bon.py" freeze r006 confirmation A3 A4 A6 --reason 'Phase 1. Sole primary comparison r005 A6 minus Independent on mean chunk nDCG@10. Frozen r004 A3 and A4 are secondary. One MLDR train internal confirmation, no further selection.'
# & $python -B "$b/bon.py" review r006 confirmation
# & $python -B "$r/review/audit.py" confirmation
# 签字后封存
# & $python -B "$r/review/check_archive.py" --seal
```

## 统计口径

- [统一评估器](../../evaluate.py) 对三份正式提交逐一使用相同 MLDR train 记录，Independent 保留种子前十，另有框架自带 rrf3、cos3、cos10。候选先申请局部窗口，再读取所申请的分数。未增加计划外重排，也没有审查答案文本或更改原生标签。
- [主审核验](review/audit.py) 调用 r001 原生目录与指标、r003 输入检查、r004 七特征独立实现、r005 位置与开关控制及配对抽样。全来源分组按原规则重建，核验上游输入摘要、无重叠来源、原生段顺序、邻段关系、10 个不重复结果、申请窗口和费用。逐问信息仅存本地 review/raw。
- 单正段 nDCG@10 取命中时的 1/log₂(1+名次)，否则为零。两边都命中时的分差之和除以总问数为 rank_delta。只有一边命中时的分差之和除以总问数为 coverage_delta。两项相加为总差。Hit@1 和 Recall@10 是二元指标。文档 Hit@10 检查返回十段中是否至少一段来自正段所在文档。
- 各来源仅一问。对相同来源有放回地联合抽样 10,000 次，随机种子 0，双侧 95% 百分位区间。对子群单独按来源抽样。所有次要指标、候选对照和子群仅作描述。原生标注段序号 0 定义文首，正文包含后续各段。近似浮点逆序不改原种子顺序。
- 窗口按单问唯一输入签名计费，尾部取最近秩。extra_raw 为每问要读取独立分的额外一步邻段数。仅对三候选与 Independent 直接用于研究解释，框架辅助参照为其实际涉及的额外段。平均额外 token 反映查询时局部输入，未计初检、缓存、硬件、索引维护和服务时延。
- 公开文件列入 [evidence.csv](review/evidence.csv)，本机私有文件列入 runtime/inventory.csv。清单不含自身。保留本机封存文件才能完整验证。
- 本次直接登记原件，未通过工作树分发新建 runtime 目录。第一次封存仅因目录缺失中止，已在本轮归档脚本中补齐创建目录的步骤。只重新执行封存和校验，不重复评分。
