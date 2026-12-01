# Hooman project brief

**Status** Initial spiking-model proposal. The [research specification](research-spec.md)
sets the project direction. This brief describes one candidate line of experiments.

## Long-term goal

Develop a neuromorphic AI. For this candidate, the working definition is a
system that learns a task from examples and uses a spiking neural network to
process input events over time and make predictions. The first milestone can run
in simulation on a CPU. Online learning and deployment on neuromorphic hardware
are separate decisions.

## Requirements for a first AI demonstration

- Choose one task with labeled examples, a defined input representation, and
  a measurable prediction outcome.
- Train the spiking model on training examples. Keep test examples separate
  and document the split, including how it avoids reusing the same underlying
  examples across training and evaluation.
- Compare with a simple conventional model on the same test examples with
  equivalent input information. Report balanced accuracy, or a task-appropriate
  metric agreed before training, and an error breakdown.
- Evaluate whether timing matters by changing event timing while preserving
  event counts. Record the effect on both models.
- Document the data source, configuration, seeds, and how to reproduce the
  results. Report spike counts as a model measurement. Hardware energy and
  latency claims require measurements on a named target.

## Candidate first tasks

| Task | What the system would learn | Conventional baseline |
| --- | --- | --- |
| Synthetic event sequences | Recognize event order on held-out sequences with timing jitter | A simple classifier using relative event times |
| Spoken keyword recognition | Identify a small set of words from audio converted to spikes, evaluated on held-out speakers | A classifier trained on the same encoded features |
| Event-camera gesture recognition | Recognize gestures from streams of pixel events, evaluated on held-out participants | A classifier using time-binned events |

Synthetic event sequences are the proposed first task. They let us control
event counts, order, and jitter with little data preparation. A real sensor
task can follow once there is a working training and evaluation pipeline.

## Proposed development sequence

1. Validate the spiking neuron model with the foundation experiment below.
2. Train and evaluate a small spiking network on the selected first task.
3. Use the results to decide whether to try a real sensor task, investigate
   online adaptation, or target specific neuromorphic hardware.

## Proposed foundation experiment

**Question** With two equal input spikes, how does the time between them affect
whether a leaky integrate-and-fire neuron fires?

1. Define a synthetic stimulus with two input spikes. Keep the spike count and
   weights fixed while varying the time between spikes.
2. Include a single-input control and test coincident and widely separated
   inputs. Add an input-count baseline to show what can be inferred from the
   total number of events alone.
3. Sweep the separation at a documented time resolution. Record input times,
   model parameters, membrane voltage, and output spike times.
4. Report the largest tested separation that produces a spike under the chosen
   parameters. Compare the measured boundary with the prediction from the
   model's exponential decay between inputs.
5. Document how to reproduce the experiment on a CPU and how to interpret the
   result, including the limits imposed by time resolution and model assumptions.

## Acceptance criteria for the timing milestone

- One input stays below threshold. The coincident pair fires once. A sufficiently
  separated pair produces no spike. The documented parameters explain all three
  outcomes.
- The sweep includes separations on both sides of the transition, and the
  observed boundary agrees with the model prediction at the tested resolution.
- Repeated runs with the same stimulus and parameters produce identical event
  times and traces. Results include one readable plot and a machine-readable table.
- The write-up distinguishes the measured behavior of the model from any claims
  about application accuracy, hardware speed, or energy use.

## Decisions before implementation

- Choose the first task and agree on what success looks like on held-out data.
- Decide whether the first version learns offline or must adapt during use.
- Decide whether any accessible hardware should constrain the design from the
  start. Choose the software stack after the task and deployment needs are clear.
