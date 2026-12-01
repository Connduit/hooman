# Research register

Problem and question IDs refer to the [research specification](research-spec.md).
The literature links establish prior work. Hooman's own observations are
recorded separately from candidate hypotheses.

| Mechanism | Hypothesis and comparison | Prior work | Hooman status and open question |
| --- | --- | --- | --- |
| Event-driven scheduling (P1, P3, RQ-02) | Updating only when input arrives reduces state updates at matched detection quality and delay. Compare two schedulers for the same timestamp rule. | [Event-based Vision](https://arxiv.org/abs/1904.08405) | Untested. At what input rate does scheduling overhead offset savings? |
| Sparse routing and local state (P1, P3, RQ-07) | Fewer active connections reduce state accesses at matched quality. Vary connectivity under one scheduler and count accesses. | [Loihi](https://doi.org/10.1109/MM.2018.112130359) | Untested. Does the reduction survive an optimized implementation and translate to less device traffic? |
| Content-addressable memory (P2, P6, RQ-01) | A learned associative store tolerates corrupted cues under a fixed byte budget. Compare with a conventional nearest-neighbor store on the same recall task. | [Hopfield Networks is All You Need](https://arxiv.org/abs/2008.02217) | Untested. How do cue noise, collisions, and stored item count affect recall? |
| Transfer from related streams (P4, P8, RQ-03, RQ-05) | Reusing learned temporal features reduces target labels needed at matched quality. Compare with training from scratch and account for source data. | [How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792) | Untested. Which changes in timing or channels preserve transfer? |
| Replay or multiple learning timescales (P5, RQ-04) | Replay reduces forgetting under a fixed feedback and storage budget. Compare with a frozen model and an ordinary online learner. | [Experience Replay for Continual Learning](https://arxiv.org/abs/1811.11682) | Untested. How much storage or additional training work buys useful retention? |
| Conditional decisions (P7, RQ-06) | Waiting or abstaining reduces errors on ambiguous events within a deadline. Compare at matched decision coverage. | [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500) | Untested. Does the policy stay calibrated under shifts? This experiment evaluates detection, while reasoning and hallucinations require separate tasks. |
| Decision traces (P9) | Recording causal input and state changes makes errors easier to diagnose. Verify explanations by intervening on inputs and comparing predicted and observed changes. | [Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292) | Untested. How much instrumentation is needed to localize errors? |

## Existing prototype evidence

Running `python3 event_order.py` at base commit `683ed90` gives zero misses
out of 120 targets for all three detectors. The timestamp and fixed spiking
detectors give zero false alarms out of 360 negatives. The learned readout
gives nine. This is a deterministic demonstration on isolated synthetic pairs.
Only its readout is fitted. Continuous scheduling, throughput, memory traffic,
energy, and broader generalization remain unmeasured. The fixed rule encodes
the known benchmark boundary and provides an oracle for clean inputs.
