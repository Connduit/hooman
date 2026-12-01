# Predicting Python program state

Run `python3 -B train_program_state.py` from the repository root. The
experiment teaches an arithmetic readout using the results of Python
addition and subtraction. It then asks for the final value of a variable
in programs with fresh variable names, reassignment, and operand values
outside the training range.

## What the model learns

Each operand gets a positive and a negative input channel. The magnitude
is represented as a spike count in the active channel. For example,
`(-3, 2)` yields counts of `(0, 3, 2, 0)`. The simulation works directly
with counts. Each operator has its own four learned weights. A training
example updates the active weights using the difference between the
model's prediction and Python's answer. A prediction uses the weighted
sum rounded to an integer.

Python's parser supplies the syntax tree. A register store tracks
assignment and lookup. The arithmetic readout supplies results for
addition and subtraction. The program text is parsed and inspected
without executing it. This first milestone uses a deliberately small
subset consisting of integer literals, variables, and assignments with
addition or subtraction. Function calls, branches, and loops are outside
the subset.

The main evaluation uses 300 generated programs with one shared
statement structure. The holdout tests arithmetic extrapolation and
variable tracking under that structure. The register rules and grammar
are supplied, and the model currently has no learned syntax or program
generation.
