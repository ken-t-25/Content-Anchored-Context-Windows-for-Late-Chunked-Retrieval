# r001 · 派发前检查

2026-12-18，美东时间。该记录只确认框架准备情况。尚未派发候选，尚未运行本轮的 validation 或 confirmation。旧集成工作树未被重新分配。

## 数据划分

[分组锁](../../../split-v1.json) · [共同规则指纹](../rules.json) · [回放明细摘要](explore-baselines.json)

三组来源数为 4,396、1,465 和 1,465。来源与查询 ID 均无交集，历史校准和先导来源均不在本轮内。先前项目研究已经看过这批开发样本。私有查询、正段、原始分数和成员名单不随 Git 分发。

## 仅探索集上的共同参照

| 方法 | nDCG@10 | Recall@10 | Hit@1 | 平均局部输入 token |
|---|---:|---:|---:|---:|
| Independent | 0.734002 | 0.860555 | 0.603731 | 0 |
| RRF3 | 0.740770 | 0.873976 | 0.605096 | 3,214.04 |
| Cos3 | 0.750815 | 0.873976 | 0.624886 | 5,918.22 |
| Cos10 | 0.751842 | 0.876479 | 0.625114 | 10,505.78 |

使用上一轮已保存分数复算，4,396 × 4 个逐查询 nDCG 值与原始记录完全一致。未重跑检索、编码器或 GPU 计时。不得将本表当作新候选结果或直接与不同分组的全体均值作配对差。主审复算命令如下。

```powershell
$b = 'benchmarks/mldr/bon'
python -B "$b/bon.py" baseline r001
python -B "$b/rounds/r001/review/verify_replay.py"
python -B -m pytest -q -p no:cacheprovider "$b/test_bon.py" --tb=short
python -B -m pytest -q -p no:cacheprovider tests benchmarks/mldr/selective/colab_validation/test_validation.py benchmarks/mldr/selective/colab_validation/test_followup.py --tb=short
```

6 项框架测试和 196 项项目及已有分析测试均通过。在临时独立 Git 仓库的关联工作树中使用合成数据走通了分发、子 Agent 重放、越界拒收、主审收件与复跑、冻结、改动拦截、验证和确认。真实数据的确认流程没有被触发。

## 正式派发前

Main 需要指定实际工作树、基线提交、派发批次和资源预算，确认各席位知道数据边界。试验数、观察到的负结果与争议都须进入当轮记录。结案以 [本轮 DoD](../DOD.md) 和 [主审决定](../DECISION.md) 为准。
