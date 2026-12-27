# Seven-day crop review
**Decision · Defer field deployment. Use the offline viewer to inspect the simulation.**

Of 500,000 deliveries, 10,000 were repeats and 21,579 further event IDs lacked an acceptable time or farm reference. The remaining **468,421** observations allow **70,263** reviews. Of these, **28,389** require an evidence check first. The full replay estimates **1,462,934 cost units saved** relative to no review. This estimate uses historical cross-fitting on different plots, including later dates. It is a scenario, without proof of realized benefits.

## Forward check

On 86,488 later observations the policy selected 12,973. It captured 26.4% of known events and missed **14,909**. Accounting for 289 reviews with unknown labels, savings range from 277,087 to 295,583 units under the supplied cost assumptions. The guarded strategy cost 124 more units than straight probability ranking on accounted charges. There is no demonstrated financial gain from this adjustment.

| Test | ROC area | Average precision | Loss MAE, points | 90% interval coverage |
|---|---:|---:|---:|---:|
| Later dates | 0.677 | 0.372 | 4.48 | 89.4% |
| Unseen plots | 0.675 | 0.359 | 4.14 | 90.5% |

For losses at or above 20%, later coverage collapsed to **0.88%**. A narrow range on the viewer should never rule out severe loss. Recent soil and canopy patterns separate two operating groups. Group 2 had lower average risk but thousands of missed events. Additional text and patches did little to improve the history benchmark.

## How to review

Open [the offline explorer](../review.html). Check the plot, time, sensor history and flagged gaps. Prioritize verification before acting on weak evidence. Each driver shows sensitivity to replacing a current measurement with the training median in percentage points.

Business_Context.json and separate dataset notes were absent. Costs and the capacity come from the supplied use case. G01–G08 are provisional references inferred from the data. Confirm them before any pilot.

All observations, outcomes and tiny canopy arrays are simulated. Accuracy and transfer to real farms are unproven. These results establish no diagnosis, agronomic efficacy or intervention benefit. Keep uncertainty visible. Field review means verification only.
