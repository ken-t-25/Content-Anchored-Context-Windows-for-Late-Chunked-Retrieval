# {{ROUND}} · 研究任务

{{QUESTION}}

## 起点与比较

{{PARENT}}

{{COMPARISON}}

分组锁为 `{{SPLIT}}`。执行约定来自根目录 `BEST_OF_N.md`。本轮人员分工由 `plan.json` 生成，运行前核对 `rules.json`。本轮各角色独立探索，主 Agent 统一评审。

| 角色 | 方向 | 目标 |
|---|---|---|
{{ROLES}}

## 主 Agent 工作区

- [本轮验收](DOD.md) · [主审决策](DECISION.md) · [回报格式](RETURN_TEMPLATE.md)
- 每个角色的代码、测试、配置与明细均在其本人目录下。分发、收件凭据在 `runtime/`。
- 主审证据放在 `review/`，含相同分组的参照结果、冻结名单、复核记录和验证汇总。逐查询数据只留在 `review/raw/`。
- 本轮约束或实验定义如在看到结果后改变，记录发生时间、原值和原因，受影响比较转为探索性。
