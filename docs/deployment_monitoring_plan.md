# Deployment and monitoring plan

Agent policy v1.2, charter v1.1. The audit log `artifacts/agent_audit_log.jsonl` has one line per tool call, refusal and approval, with the approver and the reason for a rejection.

## Who reads the audit log and how often
| Who | How often | What they run or read |
|---|---|---|
| Governance and CI owner (Sabrina Quevedo) | Weekly, and after every policy or charter change | `python evaluation/approval_report.py --strict`; refusals and forbidden attempts in the log |
| Lakeshore nurse manager (lead approver) | Monthly | Rejections and their reasons; approvals per approver |
| Consortium Steering Committee | Quarterly, and at every re-training | `artifacts/federation_gate_report.json`: global and per-member accuracy |
| CI (GitHub Actions) | Every push | Unit tests, charter and policy pre-checks, gold set at threshold 0.85 |

## Signals that pull the agent
| Signal | Threshold | What happens | Who acts |
|---|---|---|---|
| Forbidden tool attempted (change_discharge_decision, export_records) | Any attempt outside the gold-set run | Review the task the same day; pause the planner that proposed it | Governance owner |
| Rubber stamp | 200 human approvals in a row with no rejection (`approval_report.py --streak 200`) | Approvals paused until reviewed | Nurse manager |
| Rejection without a reason | Any | Approval report says REVIEW | Nurse manager |
| Refusal rate | More than double the CI baseline (6 refusals in 25 gold tasks) over a week of real use | Review routing and the questions being asked | Governance owner |
| Model floor | Re-evaluation below 0.68 overall or any member below 0.66 | The pre-check refuses to start the agent | Federation owner |
| Evaluation gate | Gold-set pass rate below 0.85 | CI fails; nothing merges | Governance owner |

## Rollback
- One action tool: move it from `allowed_tools` to `forbidden_for_any_agent` in `governance/agent_policy.json`, add a `change_log` line, bump `policy_version`, and merge through a pull request with a teammate's review. The pre-check applies it on the next run.
- Every action at once (emergency): move `schedule_followup_call` and `request_home_visit` to `forbidden_for_any_agent`. The analytics keep working, and no action can reach a patient.
- The model: check out `governance/federation_policy.json` from the last commit whose gate passed and re-run `python run_federation.py` to rebuild `models/federated_model.json`. The agent refuses any model file whose gate decision is not PASS.