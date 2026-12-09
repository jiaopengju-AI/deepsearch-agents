# Agent 行为评测（离线）

## 设置
- 用例数：6
- 模型：FakeChatModel（不调真实 API，结果可复现）
- 图：真实 `build_supervisor_graph` + `build_subagent`，只替换模型
- 时间：2026-11-02T16:29:34

## 汇总

| 指标 | 值 |
|---|---|
| 通过率 | 100.00% |
| 路由准确率 | 100.00% |
| 并行正确率 | 100.00% |
| 审批合规率 | 100.00% |
| 续跑成功率 | 100.00% |
| 平均耗时 | 17.1 ms |

## 用例

| 用例 | 结果 | 说明 | 耗时 |
|---|---|---|---|
| dispatch_task | PASS | tool_msgs=1 | 32.8 ms |
| unknown_subagent | PASS | {"ok": false, "error_code": "UNKNOWN_SUBAGENT", "message": "未知专家 '不存在的专家'，可选：['网 | 13.3 ms |
| parallel_dispatch | PASS | ids=['call_a', 'call_b'] | 20.3 ms |
| hitl_approve | PASS | written=['note.md'] | 12.3 ms |
| hitl_reject | PASS | written=[] | 10.9 ms |
| subagent_recovery | PASS | calls=2 human=1 | 13.2 ms |

## 说明

- 这组指标只衡量**编排层**：路由、并发、审批、续跑；回答质量不在范围内。
- FakeChatModel 没有工具绑定能力，生产链路上的工具 schema 由真实模型处理。
- HITL 与续跑依赖 checkpointer；没有 checkpointer 时续跑会退化成整段重放。
