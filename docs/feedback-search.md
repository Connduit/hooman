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
