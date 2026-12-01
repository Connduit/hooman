# Contextual associative memory

Run `python3 -B train_associative.py` from the repository root. The demo
teaches a kitchen mug location and an office mug location. It queries
both with a delay and an unrelated event between the cues and recall.
It then tries recall with the room missing, lets both cues expire, and
teaches a new location in the kitchen.

In [the model](../models/associative.py), room and object observations
activate separate traces. Their strengths decay exponentially with a
100 ms time constant and are calculated when an event needs them.
Together, they select a room–object conjunction. A location event
strengthens that conjunction's connection to the observed location
and weakens its competing connections. The change is bounded and depends
on the strength of the recent cues. Learning touches only the selected
conjunction.

During recall, matching conjunctions contribute activity to location
outputs. A location wins if it has enough activity and a sufficient lead
over the next candidate. A partial cue can activate several conjunctions.
An ambiguous query can return no answer. Starting a new episode clears
working memory while preserving the associations in the running process.

This is an event-driven abstraction of conjunctive coding, local
plasticity, and competition. Room and object codes are supplied directly,
and the location event serves as a teaching signal. Competition is
implemented by comparing output scores. The demo exercises explicit cue
expiry and ignored distractors. Learned weights currently live in memory
for the duration of the process.
