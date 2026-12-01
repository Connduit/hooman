"""Compare Hooman with local or hosted models on runnable project briefs."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from benchmark_programs import passes
from benchmarks.gpu_sampling import GpuSampler
from benchmarks.project_runner import check, docker, submission
from benchmarks.projects import PROJECTS, prompt
from benchmarks.python_programs import TASKS, programs
from models.competition import Competition


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request_model(endpoint: str, model: str, messages: list[dict]) -> tuple[str, dict]:
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("HOOMAN_MODEL_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    request = Request(
        endpoint, headers=headers,
        data=json.dumps({"model": model, "messages": messages, "stream": False}).encode(),
    )
    with build_opener(NoRedirects()).open(request, timeout=180) as response:
        data = json.loads(response.read(1024 * 1024))
    return data["choices"][0]["message"]["content"], data.get("usage") or {}


def run_hooman(project, budget: int) -> tuple[dict, list[dict], dict | None]:
    if project.name != "larger-integer":
        return {}, [], None
    selector = Competition()
    task = next(task for task in TASKS if task.name == "larger_integer")
    candidates = tuple(programs())
    result = selector.search(candidates, lambda source: passes(source, task.visible), budget=budget)
    graph = {
        "weights": selector.weights,
        "candidates": [{"program": c.value, "cues": c.cues} for c in candidates],
    }
    files = {"main.py": result.choice.value} if result.choice else {}
    return files, [{"selection_attempts": result.attempts}], graph


def run(args) -> dict:
    project = PROJECTS[args.project]
    brief = prompt(project)
    started = time.perf_counter()
    visible = {}
    hidden = {}
    attempts = []
    gpu_samples = []
    graph = None
    files = {}
    if args.backend == "hooman":
        files, attempts, graph = run_hooman(project, args.budget)
        generation_seconds = time.perf_counter() - started
        if files:
            visible = check(files, project.visible, args.image)
    else:
        messages = [{"role": "user", "content": brief}]
        generation_seconds = 0.0 if args.backend == "endpoint" else None
        for index in range(args.budget if args.backend == "endpoint" else 1):
            if args.backend == "endpoint":
                with GpuSampler(args.sample_local_gpu) as gpu:
                    generation_started = time.perf_counter()
                    raw, usage = request_model(args.endpoint, args.model, messages)
                    generation_seconds += time.perf_counter() - generation_started
                if sample := gpu.report():
                    gpu_samples.append(sample)
            else:
                raw, usage = args.submission.read_text(encoding="utf-8"), {}
            record = {"attempt": index + 1, "usage": usage}
            attempts.append(record)
            try:
                files = submission(raw)
            except ValueError as error:
                files = {}
                visible = {}
                feedback = f"Invalid submission: {error}"
            else:
                visible = check(files, project.visible, args.image)
                feedback = f"Visible requirements: {visible}"
            record["feedback"] = feedback
            if visible and all(visible.values()):
                break
            messages.extend([
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"{feedback}. Return a revised complete submission."},
            ])
    if files:
        hidden = check(files, project.hidden, args.image)
    status = (
        "unsupported" if args.backend == "hooman" and graph is None else
        "passed" if visible and all(visible.values()) and hidden and all(hidden.values()) else
        "failed"
    )
    return {
        "project": project.name, "brief": brief, "backend": args.backend,
        "model": args.model or "Hooman candidate search",
        "image": args.image, "budget": args.budget if args.backend != "manual" else 1,
        "status": status, "visible": visible, "hidden": hidden,
        "hidden_total": len(project.hidden), "attempts": attempts,
        "generation_seconds": generation_seconds,
        "total_seconds": time.perf_counter() - started,
        "peak_vram_mib": 0 if args.backend == "hooman" and graph is not None else None,
        "submission": files,
        "gpu_samples_mib": gpu_samples,
        "graph": graph,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", choices=PROJECTS)
    parser.add_argument("--backend", choices=("hooman", "manual", "endpoint"), default="hooman")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434/v1/chat/completions")
    parser.add_argument("--model")
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--image", default="python:3.12-alpine")
    parser.add_argument("--sample-local-gpu", action="store_true", help="sample NVIDIA VRAM during local endpoint requests")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--prompt", action="store_true", help="print just the brief and submission format")
    args = parser.parse_args()
    if args.prompt:
        print(prompt(PROJECTS[args.project]))
        return
    if args.budget <= 0:
        parser.error("budget must be positive")
    if args.sample_local_gpu and (
        args.backend != "endpoint"
        or urlparse(args.endpoint).hostname not in ("localhost", "127.0.0.1", "::1")
    ):
        parser.error("--sample-local-gpu requires a loopback endpoint")
    if args.backend != "hooman" and not args.model:
        parser.error("--model is required for external runs")
    if args.backend == "manual" and args.submission is None:
        parser.error("--submission is required for manual runs")
    try:
        if args.backend != "hooman" or args.project == "larger-integer":
            args.image = docker("image", "inspect", "--format", "{{.Id}}", args.image).stdout.strip()
        result = run(args)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        parser.exit(2, f"Benchmark error: {detail}\n")
    report = json.dumps(result, indent=2)
    if args.report:
        args.report.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
