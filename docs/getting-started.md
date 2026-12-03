# Getting started

Run these examples from the repository root with Python 3.10 or later.
They use only the standard library.

## Observe a single spiking neuron

Run `python3 -B hooman.py` to compare coincident and separated input spikes.
Add `--csv /tmp/hooman-traces.csv` to export the voltage traces.

## Run the first prototype

Run `python3 -B event_order.py`. The prototype detects A followed by B
within 20 ms. An A spike sets a trace that decays exponentially, and a B
spike checks whether that trace is strong enough for the output to fire.

The script compares a timestamp rule, a fixed spiking readout, and a readout
whose weight and bias are fitted on synthetic examples. Training and
evaluation use different random seeds and disjoint onset ranges. Both use
the same gap ranges. Each trial starts with fresh state and has one event
per channel. This tests learned timing on isolated pairs. The temporal detector below carries state across events in a stream.

## Train a temporal model

Run `python3 -B train_temporal.py` to train on one synthetic event stream
and evaluate on another. The script prints detected targets and false alarms.
See [how the temporal detector works](temporal-model.md) for its inputs,
training procedure, and evaluation limits.

## Compare online learning with frozen weights

Run `python3 -B train_online.py` to see how a detector adapts when target
events arrive farther apart than in its training data. Add
`--checkpoint /tmp/hooman-online.json` to save the adapted weights.
See the [online learning walkthrough](temporal-model.md#online-learning)
for details.

## Learn and recall object locations

Run `python3 -B train_associative.py` to see Hooman learn where a mug
belongs in two rooms, recall with a delay, and update one association.
See the [associative memory walkthrough](associative-memory.md).

## Learn and execute movement commands

Run `python3 -B train_language.py` to teach movement commands through
demonstrations and test unfamiliar combinations in a simulated world.
See the [grounded language experiment](grounded-language.md).

## Predict the result of a Python snippet

Run `python3 -B train_program_state.py` to fit arithmetic weights and
test final variable predictions. See the
[program state walkthrough](program-state.md).

## Try feedback-guided completion and reasoning

Run `python3 -B train_reasoning.py` to complete a Python expression and
find a verified equality chain with the same candidate selector. See the
[feedback-guided search walkthrough](feedback-search.md).

## Generate complete Python scripts

Run `python3 -B benchmark_programs.py --output-dir /tmp/hooman-programs`
with a fresh output directory. Hooman searches a small grammar of input,
assignment, comparison, and print blocks. It runs each candidate against
visible examples and saves the first candidate that also passes all hidden
tests. It writes `hello_world.py`, `greet_name.py`, and
`larger_integer.py` as runnable files.

```sh
python3 /tmp/hooman-programs/hello_world.py
printf 'Ada\n' | python3 /tmp/hooman-programs/greet_name.py
printf '%s\n' -2 -12 | python3 /tmp/hooman-programs/larger_integer.py
```

The prompts describe the tasks for the reader. The selector uses input and
output feedback to choose among generated scripts. This benchmark runs
repository-generated candidates with Python and compares exact stdout.
It accepts no external program submissions.

## Compare models on project briefs

See the [project comparison guide](project-comparison.md) for Hooman,
local model endpoints, manual ChatGPT submissions, and result graphs.

## Choose a program from a written request

Run `python3 -B train_prompted_programs.py` to test whether wording
changes the spiking selector's first script proposal. See the
[prompt-driven selector walkthrough](feedback-search.md#use-a-written-brief-to-drive-spiking-selection).
