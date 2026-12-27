# Defer live use

The offline assessment is ready for review. The operational system needs independent evidence before dispatch.

| Area | Evidence | Result | Risk | Next decision |
|---|---|---|---|---|
| Data reliability | 468,421 eligible observations | Review | Farm list inferred | Obtain the authoritative farm register |
| Prediction quality | 26.4% of known later events selected | Defer | Most events missed | Establish an acceptable miss rate with operators |
| Calibration | Later ECE 0.0063, unseen ECE 0.0039 | Monitor | Sparse high scores | Track calibration by plot and season |
| Generalization | Later ROC area 0.677, unseen 0.675 | Review | Only simulated plots | Test a separate season and farm network |
| Multimodal value | Configuration B selected for later dates | Review | Added input and compute costs | Require repeatable gains for added modalities |
| Capacity | 70,263 selected of 70,263 slots | Pass | No daily routing information | Keep the floor rule and define daily batches |
| Cost performance | 277,087 to 295,583 units saved on later dates | Review | Assumed benefit of a review | Verify costs in shadow operation |
| Uncertainty | 0.88% coverage for losses of 20% or more | Defer | Large losses understated | Test conditional intervals on independent evidence |
| Adversarial isolation | 28 paired tests passed | Pass | Closed vocabulary loses novel observations | Keep raw notes isolated and audit new wording |
| Operational reliability | 38 scenario runs including controls | Review | Local execution only | Test feed delays, outages and batch limits |

## Where the average fails

Later loss interval coverage was 89.4% overall and 79.7% for weak evidence. Among 2,162 outcomes with at least 20% loss, mean absolute error was 14.79 points. This outcome-defined slice diagnoses underestimation. It cannot be used to choose visits. No known Group 2 event was captured on later dates. Run a shadow evaluation with randomly audited low-ranked observations to estimate misses without selective feedback.

A falling Brier score means better probability forecasts on average. Differences by evidence state also reflect different event rates. These states flag input quality and bin reliability, with no guarantee of individual accuracy. The seven-day outcomes overlap within plots and simple exchangeability is doubtful. Intervals are empirical. The one-standard-error ranking adjustment is a sensitivity check, with no formal confidence level.

## Before a pilot

1. Obtain the farm registry and collection rules. Verify time zones, revisions and availability timestamps.
2. Freeze a versioned cutoff and score prospective batches with matured labels only. Compare probability and guarded ranking under the same capacity and sample unreviewed cases.
3. Define acceptable miss, interval and cost thresholds with the sponsor. Retest Group 2 and severe losses across seasons, including independent outcome audits.
4. Review queue latency, operator overrides, repeat visits and daily routing. Retain raw notes outside any instruction channel.

All observations, outcomes and tiny canopy arrays are simulated. Accuracy and transfer to real farms are unproven. These results establish no diagnosis, agronomic efficacy or intervention benefit. Keep uncertainty visible. Field review means verification only.
