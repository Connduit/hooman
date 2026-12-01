# Parts of a neuromorphic model

This outline describes a spiking neural network for Hooman. The example
task is to detect an A event followed by a B event within a time window.

## What makes up the model

| Part | Purpose | Hooman example |
| --- | --- | --- |
| Input representation | Defines what reaches the network and when. | Route timestamped A and B events to separate input channels. Each event produces an input spike. |
| Neurons | Hold internal state and transform incoming spikes into outgoing spikes. | A leaky integrate-and-fire neuron accumulates inputs, loses charge over time, and spikes and resets when it reaches threshold. |
| Synapses | Connect neurons and determine how a spike affects its destination. | Each connection has a weight. It can raise or lower the destination neuron's state. A connection may also have a transmission delay. |
| Network architecture | Specifies which neurons connect and the paths information takes through the network. | Let A leave a short-lived trace that B can act on. The trace can live in a neuron's existing state. |
| Output readout | Converts network activity into a task decision. | Treat a spike from the output neuron as a detection and record its time. |

## What we need to develop it

1. **Task and examples.** Define the allowed interval between A and B and
   what counts as a detection. Include reversed pairs, pairs outside the
   window, and unrelated events.
2. **Execution.** Use a CPU simulator that advances time and delivers spikes.
   Fixed time steps are a straightforward starting point. Event-driven
   scheduling is an option to evaluate when measuring work on quiet streams.
3. **Learning.** Use fixed weights for an initial behavior check. For the first
   learned model, choose what to train, how to score errors, and how to update
   the parameters from labeled examples.
4. **Evaluation.** Keep test streams separate from training and tuning. Compare
   with a timestamp-based detector and measure missed events, false alarms,
   detection delay, and computational work.

Start with these pieces. Sparse connectivity, longer-term memory, learning
during use, and dedicated hardware can be added if an experiment calls for
them. See the [experiment roadmap](experiment-roadmap.md) for candidate tests.
