# Hooman experiment roadmap

**Status** Proposed requirements for discussion.

## Shared task

Detect an A event followed by a B event within a defined time window on a
mostly quiet stream. Include reversed pairs, pairs outside the window, and
unrelated events as negatives. Give positive and negative examples comparable
event counts. Add timing jitter and distractors in controlled steps. Define
when each decision is due, how detections match targets, and how ambiguous
overlapping pairs are labeled before generating data.

Use a conventional rule that stores recent timestamps as a reference. On clean
inputs it should solve the task exactly. Compare its periodic and event-driven
versions to isolate the effect of scheduling. Then compare the event-driven
rule and a small spiking detector with the same timestamped inputs and decision
deadline. This is a controlled benchmark that can grow into a learned task if
we introduce variation that a fixed timing rule struggles to handle.

## Experiments

| Task | Change one thing | Evidence to collect |
| --- | --- | --- |
| 1. Detect a pattern while the stream is mostly idle | Validate that a spiking detector responds to the target order and that reversing or separating events changes the response. Run periodic and event-driven versions of the same detector before varying synapse count. | Missed targets, false alarms per hour, detection delay from B, and state updates per simulated second at different event rates. |
| 2. Separate activity sparsity from weight sparsity | Hold scheduling fixed and reduce network connectivity. Measure how many units fire and how many synapses each spike touches. | Active synapses, estimated state reads and writes, and detection quality. Measure actual bandwidth or energy separately on a named device. |
| 3. Retain the right event over longer delays | Extend the target window and insert distractors. Compare a single decaying trace with short and long traces, using a bounded timestamp buffer as a reference. | Miss and false-alarm rates versus delay and distractor density, plus memory footprint. |
| 4. Learn from fewer labeled examples | Introduce input channels whose roles must be learned. Compare training from scratch with reusing a timing representation learned on related streams. Give a conventional learner the same source and target examples. | Detection quality versus target labels, with source examples and pretraining cost reported separately. |
| 5. Adapt without losing earlier behavior | Shift the signal timing or noise after deployment. Compare a frozen model, an ordinary online learner, and a model with fast updates alongside slower updates or replay. Give learners the same feedback budget. | Labeled examples and time to recover, accuracy on the new stream, and retention on a held-out stream from the original conditions. |
| 6. Handle ambiguous evidence | Allow the detector to wait for another event up to a deadline or abstain. Compare with forced decisions on noisy streams and streams with dropped events. | False alarms, misses, latency, and coverage. Report abstentions separately and include abstained targets when reporting end-to-end misses. |

## First milestone

Run task 1 on CPU with a deterministic synthetic stream. Begin with clean
positives and negatives to check that all detectors agree. Then keep the
patterns fixed and vary idle duration and distractor rates independently.
Look for fewer updates during quiet periods at comparable detection quality
and delay. Report the comparison even if the conventional event-driven rule
matches or outperforms the spiking detector.

Before implementation, agree on the time window, response deadline, and
acceptable miss and false-alarm rates. Keep held-out streams separate from
ones used to set thresholds. Use the first results to decide which of the
other experiments is worth pursuing.
