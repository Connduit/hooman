# Feedback-guided search

Run `python3 -B train_reasoning.py` from the repository root.

The experiment tests whether one candidate selection mechanism can be
reused for Python completion and a small mathematical reasoning task.
[Competition](../models/competition.py) retrieves learned weights for the
active cues, ranks the remaining candidates, and tries one at a time.
A verifier provides positive or negative feedback. Only the weights for
the tried candidate's cues change, and the search stops at the first
verified result or the verification budget. Cue weights persist across
tasks in the same process. Use `learn=False` for a frozen comparison.

- **Python completion.** Combine variables, a literal, and learned
  arithmetic operations to fill in an expression. The program-state
  model holds variable bindings and evaluates each candidate with visible
  examples. Four additional examples are checked only after selection.
- **Equality reasoning.** Generate short chains from supplied equality
  facts, including a distractor branch. The verifier checks the endpoints
  and every adjacent step. The same competition mechanism ranks paths
  and reuses the weight for the multiple-step cue.

The selection mechanism is an abstraction of competing activity and
feedback-gated plasticity. Candidate generation, active cue labels, and
the verifiers are supplied. The budget limits verification attempts.
Candidates are currently enumerated before selection, so their generation
cost falls outside that budget. The demo shows reuse of a mechanism.
It does not establish transfer gains, broad Python competence, or general
theorem proving. Search weights currently live in memory for one process.

## How numerical cue weights select a candidate today

A candidate is a proposed expression or proof path paired with cue strings
such as `multi-step`, `operator:+`, or `tail:+ 1`.
[Competition](../models/competition.py) stores one scalar per cue in a
dictionary. Every unseen cue starts at zero. The candidate score is the
sum of its cue weights. Python's `max` selects the highest-scoring remaining
candidate, breaking ties in generation order. Tried candidates are removed
for the rest of the search.

The verifier returns a Boolean. With learning enabled, acceptance sets the
reward to +1 and rejection sets it to −1. Each cue attached to the tried
candidate receives this update:

```text
weight = weight + 0.1 * (reward - weight)
```

After the first failure, an active cue goes from 0 to −0.1. A later success
moves it from −0.1 to 0.01. A different candidate sharing that cue inherits
the change in its score. This can transfer useful feedback or penalize a
useful operation that appeared in an otherwise incorrect candidate. With
`learn=False`, weights stay fixed. With empty weights and learning disabled,
the tie rule gives the fixed-order baseline.

The weights here represent associations in an ordinary numerical ranker.
The implementation sums scores and chooses a maximum. It has no simulated
membrane state, spikes, inhibitory interactions, or timed eligibility
traces. A spiking simulation can still store weights as numbers. The
architectural change is how those weights influence activity and how
local activity makes them eligible for an update.

## Path to spiking competition and plasticity

| Step | What to implement | What to verify |
| --- | --- | --- |
| 1. Encode cues as events | Give each active cue a brief spike burst. Route it through explicit synapses to candidate units with leaky membrane state. Keep the existing candidate generator and verifier. | A burst can cross threshold where an isolated spike cannot. Voltage decays during quiet periods. An unrelated cue does not activate an unconnected unit. |
| 2. Let candidates compete | Route excitation from candidate units through a shared inhibitory unit. Read a winner from the first threshold crossing after the circuit settles, with an explicit tie or abstention policy. Mask tried candidates and reset transient state between attempts. | At most one candidate is selected per attempt. Suppressed losers can compete after reset. Separate test cases cover ties, quiet inputs, and retrying after a failed candidate. |
| 3. Gate plasticity with feedback | Track a decaying eligibility value at each active cue-to-candidate synapse from presynaptic and postsynaptic spikes. Apply verifier feedback as a modulatory signal. An initial three-factor rule can use `delta = rate * reward * eligibility` with bounded weights. Treat this as a biological abstraction. | No weights change with learning disabled or absent feedback. Uninvolved synapses stay unchanged. Later feedback has a smaller effect after the trace decays. Wrong answers affect the eligible connections for the chosen candidate. |
| 4. Test retention and transfer | Save learned synapses across runs. Compare fixed order, numerical ranking, frozen spiking weights, and online spiking plasticity on the same candidate sets and held-out tasks. Vary feedback delay and separate training from evaluation. | Compare hidden-test pass rate, attempts, selection latency, and spike or synapse-event counts. Check that checkpoint reload reproduces frozen choices on fresh input and measure whether updates hurt previously learned tasks. |

The first implementation milestone is **select one candidate with spiking
competition while all synaptic weights stay fixed**. Then enable plasticity
and test that feedback changes later choices through eligible synapses.
Candidate generation and the verifier can stay shared across models while
we measure what the circuit contributes.

## Run the fixed-weight spiking selector

Run each selector against the same generated scripts and tests:

```sh
for selector in fixed online spiking; do
  python3 -B benchmark_programs.py --selector "$selector" --output-dir "$(mktemp -d)"
done
```

[SpikingCompetition](../models/spiking_competition.py) routes each cue
through a fixed synapse to every candidate that uses it. It presents up
to three spikes per cue at 0, 5, and 10 ms. Each candidate integrates
incoming spikes with a 15 ms leak time constant and fires at a threshold
of 0.6. The first firing candidate activates a shared inhibitory gate.
The simulator resolves spikes on the same tick in candidate order.
If the burst ends without a spike, it abstains. After a failed verifier
check, the tried candidate is removed and the circuit starts the next
race with fresh membrane state. The verifier does not change the weights.

The benchmark prints cue spikes, synaptic deliveries, candidate and
inhibitory spikes, and total simulated decision time. Simulated time is
distinct from wall-clock runtime. On the three script tasks with the
default budget, fixed-order and numerical online search each pass all
three in 14 total attempts. Fixed-weight spiking competition passes all
three in 16 attempts. This is a software circuit with a shared inhibitory
gate and uniform default excitation. Feedback-driven plasticity is the
next milestone.

## Use a written brief to drive spiking selection

Run `python3 -B train_prompted_programs.py` to compare first choices for
larger-number and smaller-number requests. The demo gives the selector
the same pool of complete scripts each time and checks its first
proposal against visible and hidden input/output examples.

[PromptedCompetition](../models/prompted_competition.py) learns
connections from words in short labeled phrases to coding blocks.
At inference, recognized words activate cue bursts for the matching
blocks. Candidates that use those blocks receive the spikes and compete
using the same leaky circuit. A request with no recognized cues abstains
without calling the verifier.

When learning is enabled, verifier feedback moves the weights of active
word-to-block connections used by the selected candidate toward 1 on
success or 0 on failure. This prototype treats active connections on
that candidate as eligible for immediate feedback. A connection shared
by multiple candidates can affect their later races. Set `learn=False`
to hold weights fixed during evaluation.

The demo uses taught words such as “greater” and “lesser” in previously
unseen sentence phrasings. It does not learn grammar or infer unknown
synonyms. Candidate scripts and block tags are supplied by the
generator. The expense-tracker benchmark still needs a richer set of
composable blocks and demonstrations.
