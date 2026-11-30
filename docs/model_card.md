# Model card: <your consortium>, federated <outcome> model

Start from artifacts/federated_model_card.md (written by run_federation.py) and add what the generator cannot know.

## Intended use and prohibited uses
From your data card. Who uses the prediction, for what decision, and what it must never be used for.
We evaluated three differential privacy noise multipliers (0.0, 0.3, and 1.0) to measure their effects on federated model performance. With no added DP noise, overall accuracy was 0.7125, while a noise multiplier of 0.3 reduced accuracy to 0.694. Increasing the multiplier to 1.0 further reduced overall accuracy to 0.6315, causing the federation gate to return BLOCKED. Pinecrest Rural experienced the largest accuracy decrease, falling from 0.738 to 0.620 between noise settings 0.0 and 1.0. These findings demonstrate that stronger noise settings can impose unequal performance costs across consortium members. Based on our current results, a multiplier of 0.3 is a candidate for the final charter because it maintains the existing performance requirements while introducing additional noise.

## Members and data
| Member | Rows | Base rate | How this member differs (your finding) |
Lakeshore General: 2,600; 36.4%; Largest hospital and designated home member
St. Brigid: 1,400; 40.9%; Higher readmission rate than Lakeshore despite similar measured feature averages
Riverbend: 900; 48.0%; Highest readmission rate and lowest accuracy under the original federation
Pinecrest Rural: 90; 28.9%; Smallest hospital; improves with federated learning
Harbor Children's and Adults: 700; ;39.0%; Additional consortium member; further driver analysis pending

The diagnostic comparison between Pinecrest Rural and Riverbend identified age as their largest standardized feature difference at −0.89 standard deviations. The St. Brigid and Lakeshore General comparison identified a 4.5-percentage-point readmission rate difference despite a maximum measured feature difference of only 0.08 standard deviations.

Provenance: instructor-generated synthetic data, data/consortia/<hospitals>, generated <11/22>, schema.json reference statistics.

## Training
Charter version, rounds, local epochs, aggregation, clipping, secure aggregation or DP and its measured cost.

We evaluated three differential privacy noise multipliers (0.0, 0.3, and 1.0) to measure their effects on federated model performance. With no added DP noise, overall accuracy was 0.7125, while a noise multiplier of 0.3 reduced accuracy to 0.694. Increasing the multiplier to 1.0 further reduced overall accuracy to 0.6315, causing the federation gate to return BLOCKED. Pinecrest Rural experienced the largest accuracy decrease, falling from 0.738 to 0.620 between noise settings 0.0 and 1.0. These findings demonstrate that stronger noise settings can impose unequal performance costs across consortium members. Based on our current results, a multiplier of 0.3 is a candidate for the final charter because it maintains the existing performance requirements while introducing additional noise.

## Performance
| Member | Local only | FedAvg | Centralized | Gain |
Lakeshore General: 0.723, 0.715, 0.708, −0.008
St. Brigid: 0.738, 0.685, 0.720, −0.052
Riverbend, 0.693, 0.682, 0.695, −0.010
Pinecrest Rural: 0.662, 0.693, 0.735, +0.030
Harbor Children's and Adults: .708, 0.695, 0.695, −0.013

Minimum member accuracy floor experiment: We increased min_member_accuracy from 0.62 to 0.70 to test whether the federation gate would enforce a stricter performance requirement. The model maintained an overall accuracy of 0.694, exceeding the global threshold of 0.68. However, Riverbend's accuracy was 0.6825, below the new requirement of 0.70. Consequently, the federation gate returned DECISION: BLOCKED, demonstrating that the system prevents deployment when an individual hospital fails to meet the minimum accuracy requirement. This finding supports further investigation of hospital-specific model improvements before adopting a stricter accuracy floor.
We should consider retaining DP noise at 0.3 while investigating hospital-specific performance improvements, particularly for St. Brigid and Riverbend. A final decision regarding minimum member accuracy and potential local fine-tuning must be approved and documented in the federation charter.

Hospital Differences and predictor sign reversal: Our diagnostic analysis identified differences in predictor relationships across consortium members. The comorbidity_index feature had positive correlations with readmission at Lakeshore General (+0.184), St. Brigid (+0.226), Riverbend (+0.197), and Harbor Children's and Adults (+0.224), but a slightly negative correlation at Pinecrest Rural (−0.042). We also observed a reversal in the relationship between age and readmission, with negative correlations at Lakeshore General (−0.081) and St. Brigid (−0.091), compared with positive correlations at Riverbend (+0.071), Pinecrest Rural (+0.153), and Harbor Children's and Adults (+0.104). These findings indicate differences in feature-outcome associations across hospitals and support additional member-level evaluation before deployment. The team should consider hospital-specific fine-tuning or monitoring if these differences persist in further testing.


## Limitations and fairness
Per-member evaluation only unless you evaluated segments: did you? Say what you found.
The current evaluation identifies performance differences across hospitals but does not establish equal performance across patient subgroups. Pinecrest Rural has only 90 records, which may increase uncertainty in its model estimates. The analysis also identified differences in readmission rates and patient characteristics, suggesting that a single federated model may not perform equally well for every hospital. Additional evaluation of demographic and clinical segments would be necessary before making broader fairness claims.
