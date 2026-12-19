# r001 · Definition of Done

本轮要回答的问题是“固定 Independent 单索引和现有近邻候选后，哪些融合或选择策略能改善正段排序，哪些能用更少局部输入保留收益？” 主 Agent 根据证据逐项勾选，记录对应文件。未开展的环节必须解释原因及其对结论的限制。勾选仅代表该项已交代清楚。严禁用脚本的退出状态或某个指标自动宣告完成。

## 开始前

- [x] 确认研究问题、起点、分工、共同参照、计算预算、分组锁、评估器版本、调参范围和本轮不能回答的问题。见 [任务](ROUND.md)、[规则](rules.json)、[预算](DECISION.md) 和 [基线](review/PREFLIGHT.md)。
- [x] 逐项确认工作树绑定、写入边界、探索集可读性、验证与确认隔离。六席全部派发，无撤回。Main 逐份核对本地 `runtime/A*.json`、角色任务和私有输入。每树只分发了与 Main 逐字节相同的 explore 和 worker 身份文件。

## 候选回收

- [x] 对照 plan 逐一登记角色。[六份回报及复现入口](RUN.md) 和 [95 行探索台账](review/explore-trials.csv) 覆盖 50 套候选设置与对照、复拟合等。负结果 A6 及其他方向均在 [主审决策](DECISION.md) 交代。
- [x] Main 审查写入范围、特征、拟合和预测边界。30 项候选测试通过。逐查询及提交指纹与原提交一致，见[独立重放](review/explore-audit.json)。A2 来源分折、共享池重复候选及首次权重缺失问题见 [A2 回报](agents/A2/RETURN.md)，Main 重拟合逐字节一致。无须隔离的候选。
- [x] 锁定原生单正段，核验前十无缺失、无重复。对照来源表核查所有段的身份和邻接，按请求提供局部分数并复算费用。未发现静默降级或越界访问。见 [重算脚本](review/audit_replays.py)、[文档检查](review/mechanisms.py) 与 [验证审计](review/validation-audit.json)。

## 统一验证与判断

- [x] 阅读全部回报并[预登记选择理由、对照与风险](DECISION.md) 后，冻结[唯一验证名单](review/validation-slate.json)，含实现和报告指纹。六席全部验证。
- [x] 同一批 1,465 个来源完成[指标汇总](review/validation-metrics.csv)、[45 对比较](review/comparisons.csv)、[等成本对照](review/matched-cost.csv) 与 [失败分解](review/by-initial-rank.csv)。[研究报告](REPORT.md) 明确了部署开销、未测延迟及泛化边界。
- [x] [决策记录](DECISION.md) 逐项给出正反证据、负责人、重审条件与预算。历史参照逐条吻合，披露筛选和历史接触偏差。确认集仍封存。

## 归档与签字

- [x] [运行记录](RUN.md) 和 [归档清单](review/evidence.csv) 可追溯。敏感明细和权重保留本地，登记在 runtime/inventory.csv。收件范围与工作树状态核验通过，旧实验未覆盖。
- [x] Main 于 2026-12-18 在 [DECISION.md](DECISION.md) 签署完成结论和下一轮建议。没有未解决的离线有效性阻塞项。

允许无冠军结案。对探索性假设保留验证机会和具体负责人，不得将其写作已证实的结果。
