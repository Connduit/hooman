# How the temporal detector works

[train_temporal.py](../train_temporal.py) generates labeled event streams,
trains [TemporalDetector](../models/temporal.py), and evaluates its predictions.
Run `python3 -B train_temporal.py` from the repository root.

## Input and labels

Each event has a timestamp in milliseconds and a channel. The demo uses
channels A, B, and C and generates pairs with different orders and gaps.
It labels the second timestamp of each short A-to-B pair as a target.
The detector receives the whole stream in order, including activity from
other pairs. It gets target timestamps only during training.

## Fading memory and output spikes

The detector remembers the most recent timestamp for each channel. When an
event arrives, it calculates each previous channel's trace as
`exp(-elapsed_ms / tau_ms)`. The default time constant is 20 ms. Channels
that have never fired have a zero trace.

For example, when A fires at 100 ms and B arrives at 110 ms, the A trace
is about 0.61. If B arrives at 150 ms instead, the trace is about 0.08.
The detector calculates these traces before recording the new event, so the
current event never contributes to its own input features. It computes decay
on arrival and skips empty milliseconds. Each stream starts with empty
memory and must have strictly increasing timestamps.

Each incoming channel selects its own readout weights. The detector
multiplies the previous channels' traces by those weights, then adds a bias.
A score of zero or higher emits an output spike at the incoming event's
timestamp.

## Training and evaluation

Training caches one feature vector per event. The label is 1 whenever the
event timestamp is a target and 0 otherwise. The model converts the score
to a probability using a sigmoid. Over 400 passes by default, gradient
descent adjusts each channel's weights and bias to reduce binary
cross-entropy. The trace dynamics and time constant stay fixed.

The demo fits on 600 synthetic pairs and evaluates on 300 pairs generated
with a different seed. It compares predicted spike times with target
timestamps to count detections and false alarms. Both streams draw from
the same six possible gaps. This checks generalization to a new stream
under the demo's timing distribution.

## Relationship to the prototypes

[hooman.py](../hooman.py) demonstrates how two nearby inputs can make a
single leaky neuron fire. [event_order.py](../event_order.py) adds event
order on isolated pairs. It assigns A to the trace and B to the trigger
in advance, then compares fixed and learned readouts. The temporal detector
tracks every channel across a stream and fits a readout for each incoming
channel. Changing the training labels can teach it to detect a different
pair, such as C followed by A, using the same model code.
