# Project comparison

The runner gives external models a written brief and expects a JSON object
mapping Python paths to source. Each requirement invokes the submitted CLI
as a real program in a fresh Docker container. Related invocations share
a temporary working directory so persistence can be tested. The checker
keeps its tests and expected outputs on the host. The containers run as
an unprivileged user with networking disabled, read-only source, and
limits on memory, processes, CPU, writable storage, output, and step time.
Use a dedicated disposable Docker host for untrusted submissions.

## Quick start

From the repository root, use Python 3.10 or later. Install Docker locally,
start its daemon, and prepare the scoring image. Then run Hooman and open
the generated HTML file in your browser. The report is self-contained.

```sh
docker pull python:3.12-alpine
python3 -B benchmark_projects.py larger-integer --budget 8 --report hooman.json
python3 -B visualize_projects.py hooman.json --output comparison.html
```

The expense tracker tests persistence, empty state, exact decimal totals,
and input validation. Hooman's current selector can assemble the larger
integer script from building blocks. It reports the expense project as
unsupported. The Hooman adapter uses visible input/output examples,
and the endpoint adapter receives the written brief. Their attempts have
different meanings: Hooman tries a candidate script, and an endpoint
generates or revises a complete submission.

## Local dense model

Start Ollama or another server exposing OpenAI-compatible Chat Completions.
With Ollama, for example:

```sh
ollama pull qwen2.5-coder:1.5b
python3 -B benchmark_projects.py larger-integer --backend endpoint \
  --model qwen2.5-coder:1.5b --budget 8 --sample-local-gpu --report local.json
python3 -B benchmark_projects.py expense-tracker --backend endpoint \
  --model qwen2.5-coder:1.5b --budget 3 --report expense-local.json
```

Use `--endpoint` to supply a different complete Chat Completions URL.
Authenticated endpoints read `HOOMAN_MODEL_API_KEY` from the environment.
The endpoint receives visible requirement outcomes when it retries. Hidden
requirements are evaluated separately on the final submission handled by
the run. The scorer records the local Docker image ID for reproducibility.

## ChatGPT or another hosted model

Print the prompt, submit it to the model, save its raw JSON response, and
pass the file to the manual scorer. Use the actual model identifier.
Save only the JSON object, without Markdown fences. A larger-integer
submission has this shape:

```json
{"main.py":"print(max(int(input()), int(input())))"}
```

To compare directly with the quick-start run, use `larger-integer` for both
commands below. The example uses `expense-tracker` to show a multi-step
project run.

```sh
python3 -B benchmark_projects.py expense-tracker --prompt
python3 -B benchmark_projects.py expense-tracker --backend manual \
  --model "MODEL ID" --submission answer.json --report hosted.json
```

Manual runs score one submission and leave generation time and VRAM
unavailable. Hosted endpoints can report generation time and returned token
usage, while their server-side VRAM remains unavailable. For a local
loopback endpoint, `--sample-local-gpu` optionally records device-wide
baseline and sampled peak VRAM through `nvidia-smi`. This includes other
processes and can miss short peaks. Record whether the model is already
loaded, and use a quiet GPU for repeatable comparisons. Hooman's current
selector is CPU-only. The runner does not measure host RAM or energy.

## Visualization

```sh
python3 -B visualize_projects.py hooman.json local.json hosted.json --output comparison.html
```

Pass one or more JSON reports. Only list files you have generated.
Match the project, scoring image, and budget when comparing runs. Manual
runs have a one-submission budget. An `unsupported` status means the
backend did not attempt the project.

Open the generated file to inspect hidden requirement coverage, attempt
counts, generation time, and available VRAM measurements. The Hooman report includes a
cue-to-candidate graph. An edge indicates that a candidate uses the cue.
Green indicates positive weights, red indicates negative weights, and gray
indicates zero. Each line has one alpha value across its length. Opacity
scales linearly from 12% at zero to 100% at the largest absolute weight in
the graph. The minimum keeps zero-weight connections visible. Hover over
a line to see its exact signed cue weight, which can be compared across
graphs.

This graph depicts the numerical selector's connections. Dense model
reports show benchmark metrics because their internal weights are unavailable.
