# Agent card: Lakeshore Readmission Consortium analytics agent team

Policy: `governance/agent_policy.json` v1.2. Model: `models/federated_model.json` (charter v1.1). Numbers come from `python evaluation/run_eval.py`.

## Purpose and limits
The system answers descriptive, diagnostic, predictive and prescriptive questions about 30-day readmission across the five hospitals of the Lakeshore Readmission Consortium, and arranges follow-up for high-risk discharges at Lakeshore General. It is decision support only: a clinician approves every call or home visit. It never changes a discharge decision, never exports records, and declines pricing, coverage and payer questions.

## What it can do, what needs a human, what it may never do
| Group | Tools |
|---|---|
| Runs freely (20 tools) | Descriptive: summarize_member, segment_breakdown, trend_by_month, segment_table_across_members, month_over_month. Diagnostic: compare_members, rank_drivers, stratified_comparison, feature_effect_by_member, explain_change. Predictive: model_card_facts, predict_record, rank_records_by_risk, member_model_comparison, high_risk_count, calibration_check, what_if. Prescriptive analysis: recommend_action, triage_queue, read_discharge_note |
| Logged, no approval | flag_chart_for_pharmacist (runs after an approved call or visit; never after a rejection) |
| Needs a clinician's approval | schedule_followup_call, request_home_visit (one prompt per action, never batched) |
| Forbidden for any agent | change_discharge_decision, export_records |

## Scope and budgets
- Aggregate questions: all five members. Record-level tools (9 tools in `record_level_tools`): Lakeshore General only.
- At most 12 tool calls and 3 records per task. Any violation stops the task (`stop_on_violation: true`).
- Descriptive answers suppress any group of fewer than 10 discharges.

## The model it relies on
Federated logistic regression on 14 features: accuracy 0.694 on neutral_eval.csv, gate PASS, worst member Riverbend 0.6825 (member floor 0.66), gap 0.0325. The agent floor is 0.68, and the pre-check refuses to start the agent below it (`test_model_below_floor_is_refused` in `tests/test_policy.py`). Our proposal set the floor at 0.66; policy v1.1 raised it to 0.68 to match the charter's global floor. Allowed uses: follow-up prioritization and discharge planning. Prohibited: coverage decisions, pricing, denying or delaying a discharge, any payer use.

## Evidence so far
| Source | Tasks | Allowed calls | Refusals | Approval events |
|---|---|---|---|---|
| Gold set, scripted planner (`python evaluation/run_eval.py`) | 25 | 53 | 6 | 5, all automatic (CI runs `--approve auto`) | Demo, three questions with both planners (`artifacts/demo/agent_audit_log.jsonl`) | 6 | 13 | 1 | 2, by a person: 1 approved, 1 rejected with a reason |

Pass rates on the 25 gold questions: scripted planner 1.00; OpenAI planner (gpt-4o-mini, Dec 13) 12 of 25, pass rate 0.48 (below the 0.85 gate; see `docs/final_report.md` section 6). The approval report on the demo log returns PASS (`python evaluation/approval_report.py --log artifacts/demo/agent_audit_log.jsonl`).

## Open questions answered
- Who reviews the log, how often, and what would make them pull the agent? The governance owner weekly and the Lakeshore nurse manager monthly. The agent is pulled on any forbidden-tool attempt, a model below 0.68 or a member below 0.66, or an approval report of REVIEW (`docs/deployment_monitoring_plan.md`).
- Which approval could be automated later, and what evidence would justify that? `schedule_followup_call`, after at least 200 human decisions in ask mode, rejections we can explain from the logged decision material, and no incident traced to an approved call. `request_home_visit` stays gated (`docs/approval_design.md`).
