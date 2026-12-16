# 选择性上下文实验的实现与验证记录

2026-12-16。两个算法、对照组和 GPU 运行入口已实现。Colab 提示 GPU 使用量达到限额，本机的 PyTorch 仅支持 CPU。本轮没有启动 Jina 模型推理，也没有在真实数据上拟合分组权重。下列数字来自历史排名回放或分词检查。真实的 nDCG@10、Recall@10、延迟和增量更新成本仍待测量。

## 1. 同文档邻段重排

[回放脚本](verify_candidates.py) 校验了 MLDR train 索引和 Independent 排名文件的 SHA-256、查询与来源对应关系、区间连续性，以及各个邻接对的文档和顺序。回放用的是原有的 219,987 个检索段和 8,606 条查询。每条查询有一个官方正例。

| 检查范围 | 覆盖正例的查询 | 占 8,606 条的比例 |
| --- | ---: | ---: |
| 原始 Independent 前十 | 7,427 | 86.30% |
| 前十加左右直接邻段 | 7,836 | 91.05% |
| 原始前十加至少有一个合规配对的邻段 | 7,835 | 91.04% |

候选共 202,766 个，平均每条查询 23.56 个。按查询和原文顺序去重的 142,055 对中，8 对在加入两个特殊 token 后超过 1,024。额外进入候选集的 409 个正例中，408 个可以得到联合编码分数。剩下 1 个保留原始分数。前十以外的候选仍要经过重排才能进入最终前十，原先命中的正例也可能掉出前十。因此，以上覆盖变化不能当作重排后的召回增益。

## 2. 自适应边界

用固定版本的 Jina 分词器检查了两个来源互斥的 MLDR train 子集。评估样本原有 31 篇、336 段和 9 条查询。文档 2726 共 8,637 token，超过模型的 8,192 上限。沿用统一排除规则后，各方法共用 30 篇、281 段、8 条查询和 8 条正相关标注。拟合样本有 128 篇、2,004 段和 128 条查询，其中可构造 184 个有方向的训练样本。这个数量不代表获益的样本数。

| 边界规则 | 编码组 | 每段所见平均 token 数 | 去重后计划输入 token 数 |
| --- | ---: | ---: | ---: |
| Content-Anchored，k=8 | 76 | 717.19 | 41,939 |
| 固定阈值 1/8 | 71 | 738.66 | 41,929 |
| 自适应边界，手设权重 | 77 | 714.78 | 41,941 |

三份分组计划都保留了相同的 281 个原始段及其顺序。学习版需要用真实联合编码的相对分数变化生成训练标签，本轮没有该版本的实测分组。手设参数也未经调优。

## 3. 验证记录

- 完整测试集 179 项通过，其中新增 13 项。使用可控张量的测试覆盖两种方法的拟合与评估流程、缓存、边界、数据隔离、禁用 CPU 回退和更新后对齐全量重建。真实 GPU 上的数值一致性仍待确认。
- [运行元数据](plan/run.json) 和 [分组计划](plan/plan.json) 记录了样本指纹、排除原因、配置和组内 ID。输出目录只允许新建。
- 便携包共 17 个文件，689,136 字节。包内源文件与工作区一致。解压到独立目录后重新执行分词检查，除运行环境信息外两份 JSON 一致。配套 notebook 的代码单元可编译，其中的 SHA-256 与 ZIP 一致。
- ZIP 的 SHA-256 为 `b256da00e2d7351fd86a886f74cc9ae280f2d7ba1296ca755ee4cb60d0b76354`。新建的 ZIP 可能带有不同时间戳，需要使用同一次打包生成的 notebook。

## 4. 复现

本次使用 Python 3.11.1、PyTorch 2.10.0+cpu 和 Transformers 4.57.0。在项目根目录使用相同的本地数据、模型分词器缓存和独立输出目录。对应的命令如下。

```sh
python -B -m pytest -q -p no:cacheprovider tests --tb=short
python scripts/run_selective.py --native results/research-integration/mldr-smoke/mldr-train-smoke.json --fit-native results/research-integration/selective-context-v1/fit-train.json --out-dir results/research-integration/selective-context-v1/plan --plan-only
python -B benchmarks/mldr/selective/verify_candidates.py
python scripts/pack_selective_smoke.py --out-dir output/CSC2508-selective-gpu
```

复跑时为两条写文件的命令指定新目录。打包脚本会从训练集归档重新构造拟合样本。具体算法、对照组、GPU 命令和输出解释见[实现说明](../../../SELECTIVE.md)。只有 8 条评估查询的小样本适合检查流程，不支持论文级的效果结论。
