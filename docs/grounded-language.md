# Grounded language experiment

Run `python3 -B train_language.py` from the repository root. Hooman learns
word signals from two demonstrations and attempts three unseen commands
in a small simulated world. The commands include two moves with source and
destination reversed. The final exercise teaches the word “plate” during
use, then tests it in a different command.

## Model and teaching

[The demo](../train_language.py) pairs each word with a teacher-provided
signal while a move is performed. For example, “mug” is paired with the
mug's object identity, “shelf” with the shelf's location identity, and
“from” with a source marker. Objects and fixtures are symbolic world
entities. The teacher supplies the alignment between words and signals.

[The model](../models/language.py) strengthens the connection between a word
and its paired signal with a bounded local update. During inference the
strongest signal wins if it has a clear lead. A short-lived sequence state
binds the recognized object and locations to distinct roles. The model
uses timestamped words and expires an unfinished command after its memory
window. The world applies an action only if the item is at the stated
source and the destination exists. Evaluation checks both the decoded
action and the resulting world state.

## Scope

This first experiment learns vocabulary associations and tests
recombination within a supplied command structure. Its sequence state is
a symbolic stand-in for the proposed recurrent spiking circuit, and the
grammar is fixed. It expects whitespace-separated tokens and a single
movement command. Learning general syntax, grounding from unaligned
observations, and saving this model's weights are future experiments.

## Evaluate independently written instructions

Run `python3 -B evaluate_language.py examples/language-eval.jsonl` for a
smoke test. The bundled file is a small authored example. To measure
performance on natural instructions, give independent writers a starting
scene and target move, ask them how they would give the instruction, and
save their original wording in a separate JSONL file. Use separate writers
and scenes for development and final evaluation, and keep the final file
out of training and tuning.

Each line is one case:

```json
{"group":"unseen_phrasing","instruction":"Could you take the mug off the shelf and put it in the cabinet?","scene":{"mug":"shelf"},"expected":{"item":"mug","source":"shelf","destination":"cabinet"}}
```

Scenes use the current world's fixtures, `shelf`, `table`, and `cabinet`.
Use `unseen_combination` for familiar words and grammar in a new combination,
and `unseen_phrasing` for natural instructions using different wording. These
groups use the same frozen model. Put new object words in `new_word`. Each
object starts with its own copy of the frozen model. Set `"feedback":true`
on a teacher-approved case using the nine-word training template, “move
the ITEM from the SOURCE to the DESTINATION”. The evaluator scores that
prediction before teaching it. Later rows for the same object should use
different commands to test transfer after feedback.

The evaluator rejects duplicate instructions and exact training-text repeats,
ignoring case and whitespace. The dataset author supplies group labels and
is responsible for verifying novelty and annotations. Each row starts from
a fresh scene. A correct prediction must produce the expected action and
world state. Invalid or incorrect actions count as wrong, and refusals
count as abstentions. All three outcomes count toward the accuracy
denominator. This evaluator covers movement instructions in the simulated
world. Website passage comprehension would need a different task and labels.

## Compare burst-driven processing with the baseline

Run both models using the same demonstrations and evaluation cases:

```sh
python3 -B evaluate_language.py examples/language-eval.jsonl --model both
python3 -B evaluate_language.py examples/language-eval.jsonl --model both --word-interval-ms 150
```

[The burst-driven model](../models/spiking_language.py) encodes each token
as three spikes spaced 5 ms apart. Learned synapses deliver those spikes
to candidate word-signal units. Their membrane values decay between spikes.
At the end of the burst, the strongest unit emits a signal if it crosses
threshold and leads the runner-up by a minimum margin.

During teaching, the aligned signal reinforces the active word synapse.
The update is bounded and scaled by an eligibility trace calculated from
the recent presynaptic spikes. Demonstrations also supply the transitions
between roles. The most recently activated role feeds back as the context
for the next transition. Role bindings expire as their activity decays.
The destination role triggers a readout only when the object, source,
and destination bindings are still active.

This is a hybrid experiment. Word-signal units use leaky integration,
and role recurrence uses explicit transitions and timestamps. Token
boundaries and teaching alignment are supplied. The role layer is a
step toward a recurrent spiking circuit implemented with interacting
neurons. It currently inherits the wording and syntax limitations of
its demonstrations.

### Longer sequences

Run `python3 -B train_spiking_sequence.py` to decode a 29-word instruction
that moves three different objects. Each word still produces three spikes.
The model learns a continuation signal for “then” from an aligned example.
After a complete clause, that signal records the move and starts a fresh set
of role traces. The stream can therefore span several working-memory windows
as long as each clause and the transitions between clauses stay within the
timing limit. An unknown word, missing connector, expired trace, or incomplete
clause causes abstention for the entire instruction.

Use `interpret_sequence(events)` to receive an ordered list of moves. The
original `interpret(events)` interface still accepts a single move. An
ordered list can be executed in the simulated world after decoding succeeds.
