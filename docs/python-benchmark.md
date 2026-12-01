# Python expression benchmark

Run the Hooman comparisons from the repository root:

```sh
python3 -B benchmark_python.py --budget 20 --report /tmp/hooman-python.json
```

The suite tunes the ranking on four tasks from two families. Evaluation
holds out six tasks from three other families. Fixed-order search starts
with empty weights and never updates. Frozen ranking uses the tuned weights
without updates. Online ranking starts from the same tuned weights and
updates from visible feedback throughout evaluation. Every system stops at
its first visible pass or the shared per-task attempt budget. A separate
hidden check scores the selected expression. All systems use the same
exact arithmetic verifier, so the internal comparison measures candidate
selection independently of Hooman's learned arithmetic readout.

## External model comparison

Use the exact ChatGPT or other model identifier shown by your client:

```sh
python3 -B benchmark_python.py --external-model "MODEL ID" --track shared --budget 20 --report /tmp/external-shared.json
python3 -B benchmark_python.py --external-model "MODEL ID" --track broader --budget 20 --report /tmp/external-broader.json
```

For each task, open a fresh conversation with tools disabled. Paste the
printed prompt and supply the model's one-line response verbatim. For a
retry, use the same conversation. The report records prompts, answers,
feedback, invalid answers, attempts, and hidden pass status. Hidden inputs
are kept out of the prompts and feedback. They are reproducible from the
source and should be kept inaccessible to the external model during a run.

The shared track uses Hooman's grammar. The broader track allows more
ordinary Python expression constructs, including conditional expressions
and a few arithmetic built-ins. It evaluates an allowlisted syntax tree.
Full functions, loops, imports, and arbitrary code execution are outside
this track. Results from the broader track describe a different search
space, so use the shared track for direct comparisons of pass rate and
attempt count.

This small benchmark uses synthetic arithmetic families. The results
measure expression completion within its stated task and budget.
