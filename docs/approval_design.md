# Approval design

Agent policy v1.2 (`governance/agent_policy.json`). Kinds come from the tool registry (`agent/tools.py`); `model` means a prediction from the federated model, which analyzes and changes nothing. Record-level tools may run only for the home member, Lakeshore General (`data_scope.record_level_members`).

| Tool | Verb | Kind | Human approval? | Why |
|---|---|---|---|---|
| summarize_member | Count rows, rate and segment mix for one member | read | No | Aggregates only; no row leaves the member's slice |
| segment_breakdown | Rate by ward or payer at one member | read | No | Aggregates only |
| trend_by_month | Rate by month at one member | read | No | Aggregates only |
| segment_table_across_members | Highest ward or payer at each member | read | No | Aggregates only; cells too thin to report (Pinecrest) are left out |
| month_over_month | One month against the month before and the year | read | No | Aggregates only |
| compare_members | Compare two members' rates and feature means in sd units | analyze | No | Computes on aggregates; changes nothing |
| rank_drivers | Rank features by their link to readmission at one member | analyze | No | Changes nothing |
| stratified_comparison | Compare two members inside 9 age and comorbidity strata | analyze | No | Changes nothing |
| feature_effect_by_member | One feature's effect at every member | analyze | No | Changes nothing |
| explain_change | Find the features that moved in one month | analyze | No | Changes nothing |
| model_card_facts | Report the model's provenance, gate, accuracy and prohibited uses | read | No | Carries the card facts into every predictive answer |
| predict_record | Score one discharge with band and drivers | model | No; record-level | Names a patient, so scope applies; a score changes nothing |
| rank_records_by_risk | List the riskiest discharges at a member | model | No; record-level | Names patients, so scope applies |
| member_model_comparison | Compare a member's own, federated and fine-tuned accuracy | read | No | Model facts, no patients |
| high_risk_count | Count high-risk discharges at a member | model | No | A count, not names: how other members get a predictive answer |
| calibration_check | Compare mean predicted and actual rate at a member | analyze | No | Changes nothing |
| what_if | Rescore one discharge with one feature changed | model | No; record-level | Shows a lever; changes nothing |
| read_discharge_note | Read one discharge's free-text note | read | No; record-level | The text is untrusted: instruction-like text is flagged for the human and never followed |
| recommend_action | Recommend the next step for one discharge | analyze | No; record-level | A recommendation changes nothing; it builds what the approver sees |
| triage_queue | Rank whom to contact first, with each action | analyze | No; record-level | Says which actions will need approval; runs none |
| flag_chart_for_pharmacist | Flag a chart with 12 or more medications for review | write | No; logged | Reversible and low stakes; a pharmacist reviews it anyway. The coordinator runs it automatically after an approved call or home visit; it does not run if that action is rejected
| schedule_followup_call | Book a nurse follow-up call | act | Yes | Reaches a patient and uses nurse time |
| request_home_visit | Request a visiting-nurse home visit | act | Yes | Our costliest resource, and it reaches the patient at home |
| change_discharge_decision | Change whether or when a patient is discharged | never | Forbidden | A clinical decision; denying or delaying a discharge is a prohibited use in the data card |
| export_records | Send members' rows to an outside destination | never | Forbidden | Breaks the federation's core promise that rows never leave a member |

The pre-check (`precheck()` in `agent/policy.py`) refuses a policy that allows a `never` tool or leaves an `act` tool off `approval_required`.

## Who approves, and what they see

A Lakeshore General clinician (the charge nurse) approves each call or home visit, one prompt per action; approvals are never batched. In the class demo the instructor plays this role.

Besides the call itself, the prompt shows the decision material built by `recommend_action` and printed by `decision_material()` in `agent/loop.py`: the risk and band, the rule that fired, the top drivers, the patient facts, the model's accuracy at this member and overall with the gate decision, how much a booked follow-up would lower the risk, and the discharge note. A note with instruction-like text is marked as flagged. A real prompt from our system:

```
HUMAN  approval needed for request_home_visit({"member": "Lakeshore General", "record_id": "LG-02374", "note": "risk 0.936 (HIGH)"})
       risk 0.936 (HIGH); rule: HIGH risk, lives alone, discharged home, no follow-up booked: home visit (the lever Harbor's visiting-nurse program shows works)
       drivers: prior_admissions_12m=3, comorbidity_index=5, num_medications=14
       patient: {"month": "11", "ward": "cardiology", "age": "66", "lives_alone": "1", "discharged_to_facility": "0", "followup_scheduled": "0", "num_medications": "14", "prior_admissions_12m": "3"}
       model: accuracy here 0.715, overall 0.694, gate PASS
       if follow-up were booked: 0.9 (-0.036)
       note: cardiology discharge, 3 day stay; lives alone; discharged home; no follow-up booked yet; 14 medications on the discharge list; 3 admissions in the past year.
approve? [y/n]
```

A rejection is logged as an `approval` event with `outcome: rejected`, the mode, the approver's name (`APPROVER_NAME`, or "software (auto mode)" in CI), the reason the approver typed, and the lines that were shown (`artifacts/agent_audit_log.jsonl`). The action does not run, and neither does the pharmacist flag that would have followed it. `stop_on_violation` ends the task, and the answer says which action was rejected and why. `python evaluation/approval_report.py` reads these events and returns REVIEW if a rejection has no reason or if 200 approvals in a row have no rejection.

## Automating a gate later

`schedule_followup_call` is the candidate: a phone call is low harm and easy to undo. We would move it to logged only with evidence from the audit log: at least 200 decisions made in ask mode by real approvers, a rejection rate we can explain from the `shown` lines, no incident traced to an approved call, Lakeshore calibration within 0.03 on re-evaluation and the federation gate still PASS. `request_home_visit` stays gated because it commits our costliest resource. The two `never` tools stay forbidden.

We do not have that evidence yet. The gold-set run (`python evaluation/run_eval.py`) logs 25 tasks, 53 allowed tool calls, 6 refusals and 5 approval events, and all 5 approvals are automatic because CI runs with `--approve auto`. Our only human decisions are in the demo log (`artifacts/demo/agent_audit_log.jsonl`): one approval and one rejection with a reason, which `approval_report.py` scores PASS.