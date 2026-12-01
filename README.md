# hooman

man vs. machine
neuromorphic computing

Hooman investigates whether brain-inspired computational principles can improve
AI capability, efficiency, and adaptation. The [research specification](docs/research-spec.md)
sets the direction. The [research register](docs/research-register.md) tracks
hypotheses and evidence, and the [benchmark design](docs/benchmark-design.md)
describes how candidate mechanisms could be compared.

The [project brief](docs/project-brief.md) records the initial spiking-model
proposal.

The [AI bottleneck notes](docs/ai-bottlenecks.md) identify problems that could
shape the first research question.

The [experiment roadmap](docs/experiment-roadmap.md) turns those bottlenecks
into proposed tasks on a shared benchmark.

The [model outline](docs/model-outline.md) describes the components of a
spiking model and what we need to train and evaluate it.

## Run the first prototype

From the checkout, run `python3 event_order.py` with Python 3.10 or later.
It uses only the standard library. The prototype detects A followed by B
within 20 ms. An A spike sets a trace that decays exponentially, and a B
spike checks whether that trace is strong enough for the output to fire.

The script compares a timestamp rule, a fixed spiking readout, and a readout
whose weight and bias are fitted on synthetic examples. Training and
evaluation use different random seeds and disjoint onset ranges. Both use
the same gap ranges. Each trial starts with fresh state and has one event
per channel. This tests learned timing on isolated pairs. Continuous
streams, scheduling comparisons, and hardware measurements are future
experiments.

## Train a temporal model

Run `python3 -B train_temporal.py` to fit a model on a synthetic event stream
and evaluate it on a stream generated with a different seed. The model uses
leaky traces of recent channel activity. It learns which traces should
trigger an output spike for each incoming channel. It maintains state
across successive events within a stream.

The experiment labels short A-to-B pairs. Training updates the readout
weights and biases. The trace dynamics and time constant are fixed.
This demo uses a fixed set of short and long gaps, with a margin between
them. Its results cover that distribution.

See [how the temporal detector works](docs/temporal-model.md) for a walkthrough
of its fading memory, training, and output spikes.
