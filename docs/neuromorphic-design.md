# Neuromorphic design direction

Hooman prioritizes mechanisms grounded in biological neural computation.
Choose the simplest abstraction that preserves the biological property we
want to test. For each mechanism, document its biological inspiration, the
simplifications we made, and what evidence would make us revise the design.

## Design priorities

| Biological inspiration | Proposed implementation |
| --- | --- |
| Neurons integrate inputs over time and communicate through spikes | Use event-driven updates, local membrane state, threshold firing, and decay. Measure activity and work during quiet periods. |
| Synapses can change in response to local activity and modulatory signals | Start with a local eligibility trace built from pre- and postsynaptic activity. Use a feedback signal to gate updates to recently active synapses. |
| Recent experience can influence processing over several timescales | Use decaying neural or synaptic traces for short delays. Add a separate maintenance mechanism only when the task requires longer delays. |
| Cues can reactivate learned associations | Use sparse conjunctive activity for combinations such as room and object. Retrieve a location through learned synapses and let competing outputs inhibit one another. |
| Neural circuits regulate their activity | Track firing rates and weight growth. Add bounded plasticity and test whether homeostatic regulation helps when activity drifts. |

Spiking timing and locality are priorities. CPU simulation, abstract input
populations, and an externally supplied feedback signal are reasonable
simplifications for the first experiment. Hooman's current temporal model
uses biologically inspired fading traces and a supervised logistic readout.
Its online gradient updates are a starting reference for studying local
plasticity.

## Next candidate experiment

Present room, object, and location as successive events. Teach two contexts
that share an object but associate it with different locations. Query with
room and object alone, then introduce a new location in one context. Measure
recall after a delay, the experiences required to learn the update, and
retention of the other association. Include partial cues and distractors.
Record whether ambiguous cues lead to competing activity or abstention.

Compare with a dictionary on exact cues and a simple similarity-based
retriever on partial cues. The controls help us identify what the neural
mechanism contributes. Save learned synaptic strengths in checkpoints.
Start short-lived traces fresh when beginning a new session.

Fast and slow plasticity, replay, and consolidation are follow-up candidates
if the first experiment exposes interference or poor retention. The
[foundational research specification](research-spec.md) provides the broader
questions and evaluation criteria.
