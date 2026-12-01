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
