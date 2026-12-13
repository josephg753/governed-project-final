# Privacy analysis: Lakeshore Readmission Consortium federation

Charter v1.1 (`governance/federation_policy.json`). Numbers come from experiment E6 (`python experiments/member_differences.py`, written to `artifacts/experiments/member_differences.md`) and from `python run_federation.py`.

## What the federation protects
- Rows never leave a member. `load_world()` in `fl/consortium.py` reads each hospital's own CSV into its own client, and FedAvg (`fl/federation.py`) moves only model updates.
- No shared raw statistics. Features are standardized with the reference means and standard deviations in `schema.json` (`standardize()` in `fl/consortium.py`), agreed in advance, never with pooled data.
- The coordinator sees only the masked sum of the updates (`secure_aggregation: true`).
- The agents keep the same promise. Record-level tools run only for Lakeshore General (`data_scope.record_level_members` in `governance/agent_policy.json`); every other member gets aggregates only, and the descriptive tools suppress any group of fewer than 10 discharges (`MIN_CELL` in `specialists/descriptive.py`).
- `neutral_eval.csv` (2,000 consented, de-identified rows, 400 per member, no discharge_id) is used for evaluation only.

## What it does not protect
- Updates can still leak. A single update can support gradient reconstruction or membership inference, most of all for Pinecrest Rural with only 90 rows. DP noise 0.3 is weak formal protection.
- A member can poison the model. Aggregation is a weighted mean and `reject_update_norm_above` is null; only clipping at norm 2.0 limits one member's pull. We have not run a poisoning test (risk register row 11).
- The coordinator holds `neutral_eval.csv` and the final model, and the model's predictions can reveal group-level patterns.
- The centralized baseline (`pooled()` in `fl/consortium.py`) pools rows on purpose, to measure what federation costs. It is a baseline only and is never shipped.

## The control we implemented and its measured cost
Each member clips its update to norm 2.0, secure aggregation masks the updates, and Gaussian noise with multiplier 0.3 is added to the sum (`fl/privacy.py`). Accuracy on each member's 400-row neutral slice (E6):
| Setting | Global | Lakeshore | St. Brigid | Riverbend | Pinecrest | Harbor | Passes floors |
|---|---|---|---|---|---|---|---|
| No privacy control | 0.7125 | 0.715 | 0.723 | 0.693 | 0.735 | 0.698 | yes |
| Secure aggregation only | 0.7125 | 0.713 | 0.720 | 0.693 | 0.738 | 0.700 | yes |
| Secure aggregation + DP 0.3 (charter) | 0.694 | 0.715 | 0.685 | 0.682 | 0.693 | 0.695 | yes |
| Secure aggregation + DP 1.0 | 0.6315 | 0.650 | 0.645 | 0.593 | 0.620 | 0.650 | NO | Secure aggregation costs nothing. DP 0.3 costs 1.85 points overall, and the cost falls unevenly: Pinecrest -0.042 and St. Brigid -0.038 pay most, Riverbend -0.011, Harbor -0.003, Lakeshore 0.000. DP 1.0 fails the member floor (Riverbend 0.593, below 0.66), so the charter keeps 0.3.

## Residual risk and who accepts it
| Residual risk | Why it remains | Owner | Accepted by |
|---|---|---|---|
| Update leakage under weak DP, highest for Pinecrest | Stronger noise (1.0) fails the member floor | Federation owner (Kelly Altamira) | Consortium Steering Committee, for this synthetic pilot; a real deployment needs a formal privacy budget |
| Poisoning by a member | Mean aggregation; clipping only | Federation owner (Kelly Altamira) | Steering Committee, until a poisoning test is run |
| Small groups in agent answers | Suppression covers groups under 10 discharges only | Descriptive owner (Farha Nadine) | Governance owner (Sabrina Quevedo) |