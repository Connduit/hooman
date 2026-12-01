"""Render project comparison reports and Hooman cue connections as static HTML."""

import argparse
import json
from html import escape
from pathlib import Path


def graph_view(graph: dict, graph_index: int = 0) -> str:
    weights = graph["weights"]
    candidates = graph["candidates"]
    cues = sorted({cue for candidate in candidates for cue in candidate["cues"]})
    height = 50 + 55 * max(len(cues), len(candidates))
    positions = {cue: 45 + 55 * index for index, cue in enumerate(cues)}
    parts = [f'<svg viewBox="0 0 820 {height}" role="img" aria-label="Cue-to-candidate connections">']
    scale = max((abs(weights.get(cue, 0)) for cue in cues), default=0) or 1
    gradients = {}
    parts.append("<defs>")
    for index, cue in enumerate(cues):
        weight = weights.get(cue, 0)
        magnitude = abs(weight) / scale
        gradient = f"cue-{graph_index}-{index}"
        gradients[cue] = gradient, magnitude
        neutral = (146, 146, 148)
        signed = (23, 112, 87) if weight > 0 else (180, 68, 55)
        channels = [round(start + magnitude * (end - start)) for start, end in zip(neutral, signed)]
        color = "#{:02x}{:02x}{:02x}".format(*channels)
        parts.append(
            f'<linearGradient id="{gradient}" gradientUnits="userSpaceOnUse" '
            'x1="185" y1="0" x2="450" y2="0">'
            '<stop offset="0%" stop-color="#929294"/>'
            f'<stop offset="100%" stop-color="{color}"/></linearGradient>'
        )
    parts.append("</defs>")
    for index, candidate in enumerate(candidates):
        y = 45 + 55 * index
        for cue in candidate["cues"]:
            weight = weights.get(cue, 0)
            gradient, magnitude = gradients[cue]
            width = 1 + magnitude * 5
            parts.append(
                f'<line x1="185" y1="{positions[cue]}" x2="450" y2="{y}" '
                f'stroke="url(#{gradient})" stroke-width="{width}"><title>{escape(cue)} '
                f'{weight:+.3f}</title></line>'
            )
    for cue, y in positions.items():
        parts.append(f'<text x="8" y="{y + 4}">{escape(cue)} ({weights.get(cue, 0):+.3f})</text>')
    for index, candidate in enumerate(candidates):
        y = 49 + 55 * index
        program = " ".join(candidate["program"].split())
        label = program if len(program) <= 48 else program[:45] + "…"
        parts.append(f'<text x="459" y="{y}"><title>{escape(program)}</title>{escape(label)}</text>')
    return "".join(parts) + "</svg>"


def render(reports: list[dict]) -> str:
    sections = []
    for index, report in enumerate(reports):
        passed = sum(report["hidden"].values())
        total = report["hidden_total"]
        width = 100 * passed / total if total else 0
        generation = report.get("generation_seconds")
        generation_label = f"{generation:.2f} s" if generation is not None else "Unavailable"
        samples = report.get("gpu_samples_mib", [])
        peaks: dict[str, int] = {}
        for sample in samples:
            for device, value in sample["peak_by_device"].items():
                peaks[device] = max(value, peaks.get(device, 0))
        vram = report.get("peak_vram_mib")
        if peaks:
            memory_label = ", ".join(f"GPU {device}: {vram_peak} MiB" for device, vram_peak in peaks.items())
        else:
            memory_label = f"{vram} MiB" if vram is not None else "Unavailable"
        attempts = report["attempts"]
        if report["backend"] == "hooman":
            attempt_label = f"{sum(item['selection_attempts'] for item in attempts)} candidate attempts"
        else:
            attempt_label = f"{len(attempts)} submissions"
        requirements = "".join(
            f"<li>{escape(name)} — {'pass' if result else 'fail'}</li>"
            for name, result in report["hidden"].items()
        )
        sections.append(
            f'<section><h2>{escape(report["model"])} · {escape(report["project"])}</h2>'
            f'<p>{escape(report["status"])} · {passed}/{total} hidden requirements passed</p>'
            f'<div class="track"><div class="bar" style="width:{width}%"></div></div>'
            f'<p>{attempt_label} · Generation {generation_label} · VRAM {escape(memory_label)}</p>'
            f'<ul>{requirements}</ul>'
            + (
                "<h3>Final cue weights</h3><p>Lines fade from gray toward green for positive weights "
                "or red for negative weights. Color intensity and thickness are scaled to the strongest "
                "weight in this graph. Zero stays gray.</p>"
                + graph_view(report["graph"], index) if report.get("graph") else ""
            )
            + "</section>"
        )
    return """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Hooman project comparison</title>
<style>
body{font:16px system-ui;background:#f5f5f0;color:#202422;margin:0}
main{max-width:940px;margin:auto;padding:2rem 1rem}section{background:white;padding:1.4rem;margin:1rem 0;border:1px solid #deded8}
.track{height:14px;background:#e9ebe8}.bar{height:100%;background:#177057}
svg{width:100%;font:12px monospace}h2{margin-top:0}
</style><main><h1>Hooman project comparison</h1>""" + "".join(sections) + "</main></html>"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    args.output.write_text(render(reports), encoding="utf-8")


if __name__ == "__main__":
    main()
