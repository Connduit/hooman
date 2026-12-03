# Neuromorphic AI Prototype

This repository contains a small, dependency-free spiking continual-learning
prototype. It is intended as a first research scaffold, not as a ChatGPT-scale
language model.

## Project layout

```text
neuromorphic_ai/
├── neuromorphic_ai/   # Reusable model, memory, event, and checkpoint code
├── tools/             # Runnable experiments and demos
├── tests/             # Automated test suite
├── data/              # Starter and user-provided datasets
├── checkpoints/       # Saved developmental model states
└── README.md
```

Run tools as modules from the project root, for example:

```text
python -m tools.serious_experiment --help
```

## What is implemented

- Leaky integrate-and-fire neurons
- A fixed recurrent spiking reservoir
- A plastic online-trained readout
- Bounded episodic replay memory
- Optional bounded local input-synapse plasticity
- Synthetic temporal spike patterns
- A conventional dense online baseline
- Sequential retention evaluation
- CSV sensor-sequence ingestion and rate encoding
- Tests for learning, replay, and plasticity
- Layered stable, adaptive, episodic, and external memory
- A small character-level spiking language model
- A hierarchical word-level spiking language model
- Sparse event-driven LIF processing with local STDP
- Persistent decaying working memory
- Persistent event-driven membrane state for streaming inference

The reservoir is the stable part of the model by default. The readout is the
plastic part, and replay can rehearse older examples while new examples arrive.
Input-synapse plasticity is optional and bounded by homeostatic activity control;
it can be enabled for experiments without making the default model unstable.

## Run it

From this directory:

```text
python -m neuromorphic_ai.core
```

The prototype uses only the Python standard library. Options are available for
shorter or larger experiments:

```text
python -m neuromorphic_ai.core --epochs 20 --samples 50 --hidden 96
```

Run the sequential-task forgetting experiment with replay:

```text
python -m neuromorphic_ai.core --sequential-demo --replay-capacity 128 --replay-per-update 8
```

Enable bounded local synaptic plasticity:

```text
python -m neuromorphic_ai.core --plasticity-rate 0.002
```

## Train on sensor data

The loader accepts one row per timestep. Rows sharing a `sequence_id` become
one temporal example. Every sequence must have one label. Sensor columns must
be numeric:

```text
sequence_id,label,timestamp,temperature,vibration
motor-001,healthy,0,22.1,0.04
motor-001,healthy,1,22.2,0.05
motor-002,fault,0,71.4,0.83
motor-002,fault,1,72.1,0.91
```

Train directly from a file:

```text
python -m neuromorphic_ai.core --csv data/motors.csv --epochs 20 --hidden 64
```

The loader normalizes each sensor feature and converts it into deterministic
rate-coded spikes. This keeps the prototype dependency-free while preserving
the temporal structure of real sensor streams.

## Sparse event backend

The event backend uses sparse synapse lists and updates only neurons reached by
incoming spike events. It also supports bounded local STDP updates and
persistent decaying working memory:

```text
timestamp,channel,magnitude,label
0.002,vibration_x,0.81,fault
0.004,vibration_x,0.92,fault
0.010,temperature,0.74,fault
```

Run it with:

```text
python -m tools.event_demo data/events.csv --hidden 64 --learn
```

This is a software reference backend. It is event-driven algorithmically, but
it still runs on a conventional CPU. The sparse interfaces are intentionally
separate so a later Lava, SpiNNaker, FPGA, or other hardware backend can use
the same event and synapse abstractions.

## Learning layers

The repository now has separate learning and memory layers:

- `StableKnowledge`: foundational facts protected from online overwrites.
- `AdaptiveMemory`: confidence-weighted facts that can be updated.
- `EpisodicMemory`: bounded recent experiences.
- `ExternalMemory`: searchable documents and reports.
- `LayeredMemory`: selective retrieval and important-episode consolidation.
- `SpikingLanguageModel`: a small next-character predictor with a spiking
  reservoir and plastic readout.
- `HierarchicalSpikingLanguageModel`: separate concept and next-token heads
  over a shared spiking state.

Try the language layer with a plain-text corpus:

```text
python -m tools.language_demo data/corpus.txt --prompt "The " --epochs 5
```

This is a research-scale language model, not a modern LLM. It demonstrates the
learning objective and interfaces needed before scaling vocabulary, context,
memory, and model capacity.

Try the hierarchical language layer:

```text
python -m tools.concept_language_demo data/corpus.txt --prompt "the motor" --epochs 5
```

Its concept head predicts a semantic category while its token head predicts
the next word or punctuation token. The response path retrieves relevant
layered memories before generating text. It is still a research-scale model:
the reservoir is fixed and it does not use transformer-scale attention.

## Non-demo language benchmark

Use separate files for training, validation, and testing. The vocabulary is
built from `train.txt` only, and the evaluator reports held-out token accuracy,
top-3 accuracy, perplexity, OOV rate, and concept accuracy:

```text
python -m tools.evaluate_language ^
  --train data/train.txt ^
  --validation data/validation.txt ^
  --test data/test.txt ^
  --concept-map data/concepts.json ^
  --epochs 10
```

On Git Bash, replace `^` with `\` or put the command on one line. The concept
map is a JSON object mapping known target words to semantic categories:

```json
{
  "motor": "equipment",
  "pump": "equipment",
  "hot": "state",
  "safe": "state",
  "stop": "action"
}
```

The benchmark defaults to a train-derived hybrid tokenizer: frequent words stay
whole while rare or unseen words are decomposed into characters. Use
`--tokenizer word` to compare against whole-word tokenization. This addresses
the first serious-evaluation gaps: train-only vocabulary construction,
held-out validation and test sets, explicit unknown-token accounting,
reproducible metrics, and optional local core plasticity via
`--plasticity-rate`.

Prepare those splits from a real line-oriented corpus. Exact duplicate lines
are removed before splitting so they cannot leak across datasets:

```text
python -m tools.prepare_benchmark data/raw_corpus.txt --output data/real
```

The serious harness now compares the spiking model with several references:

- Uniform random prediction
- Training-set unigram frequency
- Add-one bigram and trigram models
- Dense online softmax model over the previous eight tokens

It reports exact accuracy, top-3 accuracy, cross-entropy, perplexity, corpus
token counts, OOV rate, and event sparsity. This makes the experiment useful
even before comparing against a large transformer.

## Persistent event-driven language state

The streaming model combines the sparse event backend with persistent working
memory. Unlike the batch model, it does not reset its concept state after every
token:

```text
python -m tools.streaming_demo data/corpus.txt
```

Enter multiple prompts in one session to exercise state persistence. This is
still experimental: the event reservoir is a software reference implementation
and the language readout remains small.

## Serious experiment harness

Run a validation-selected spiking experiment against a dense last-token
baseline:

```text
python -m tools.serious_experiment ^
  --train data/train.txt ^
  --validation data/validation.txt ^
  --test data/test.txt ^
  --epochs 20 ^
  --hidden 128 ^
  --continual-check
```

Add `--incremental` to use the persistent event-driven training loop:

```text
python -m tools.serious_experiment ^
  --train data/train.txt ^
  --validation data/validation.txt ^
  --test data/test.txt ^
  --epochs 10 ^
  --hidden 128 ^
  --incremental
```

The harness reports per-epoch validation perplexity, restores the best
validation checkpoint, evaluates once on held-out test data, and reports:

- Spiking token accuracy, top-3 accuracy, and perplexity
- Dense baseline accuracy and perplexity
- Event sparsity and estimated active-update ratio
- Sparse input and recurrent synapse counts
- Test context length and vocabulary size
- Sequential retention/perplexity after learning a second corpus segment

Enable local recurrent/input plasticity for an experimental run with
`--plasticity-rate 0.002`. Keep a run without plasticity as the baseline.
Use `--replay-capacity 256 --replay-per-update 2` to rehearse prior language
examples during online updates.

During execution, the harness prints training percentage, epoch progress,
checkpoint decisions, test stages, and total elapsed time.

It also writes live recovery state to `runs/serious_experiment/`:

```text
status.json
epochs.jsonl
```

Inspect a running or interrupted experiment from another terminal:

```text
python -m tools.run_status
```

Each completed epoch has a UTC timestamp, elapsed time, validation metrics,
and checkpoint decision. If the process stops unexpectedly, `status.json`
remains in `running` state and reports the last confirmed epoch and progress.

## Developmental checkpoints

The model can be trained through staged checkpoints:

```text
python -m tools.developmental_train --stage baby ^
  --train data/train.txt ^
  --validation data/validation.txt ^
  --output checkpoints/baby.json ^
  --hidden 64
```

Resume that learned state at the adolescent stage:

```text
python -m tools.developmental_train --stage adolescent ^
  --train data/train.txt ^
  --validation data/validation.txt ^
  --resume checkpoints/baby.json ^
  --output checkpoints/adolescent.json ^
  --hidden 64
```

Evaluate any saved stage without modifying it:

```text
python -m tools.developmental_eval ^
  --checkpoint checkpoints/adolescent.json ^
  --test data/test.txt
```

Checkpoints preserve the vocabulary, model weights, synapses, replay examples,
stable knowledge, adaptive knowledge, episodic memory, external documents, and
stage metrics and runtime metadata. Saves are atomic, and the checkpoint schema
is validated on load. Inspect a checkpoint without restoring the model:

```text
python -m tools.checkpoint_inspect checkpoints/adolescent.json
```

The default stage schedule increases epochs, replay capacity,
and long-term stability from baby to adult. Keep the same hidden size when
resuming; changing network size requires an explicit weight-expansion step.

Run tests with:

```text
python -m unittest discover -s tests -v
```

## Research steps

1. Replace synthetic patterns with spoken commands or sensor data.
2. Add reward-modulated plasticity.
3. Add associative retrieval over episodic memories.
4. Compare event counts and energy on neuromorphic hardware.
