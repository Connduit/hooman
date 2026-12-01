"""Validate submissions and run black-box requirements in disposable containers."""

import json
import re
import selectors
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from benchmarks.projects import Requirement, Step

MAX_SOURCE_BYTES = 64 * 1024
MAX_OUTPUT_BYTES = 16 * 1024
FILE_NAME = re.compile(r"(?:[A-Za-z_][A-Za-z_0-9]*/)*[A-Za-z_][A-Za-z_0-9]*\.py")


def submission(raw: str) -> dict[str, str]:
    if len(raw.encode()) > MAX_SOURCE_BYTES:
        raise ValueError("submission exceeds the size limit")
    files = json.loads(raw)
    if not isinstance(files, dict) or "main.py" not in files or len(files) > 20:
        raise ValueError("expected up to 20 Python files including main.py")
    for name, source in files.items():
        if not FILE_NAME.fullmatch(name) or not isinstance(source, str):
            raise ValueError("invalid file path or source")
    return files


def docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=15, check=True,
    )


def matches(container: str, step: Step) -> bool:
    with tempfile.TemporaryFile() as stdin:
        stdin.write(step.stdin.encode())
        stdin.seek(0)
        with subprocess.Popen(
            ["docker", "exec", "-i", container, "python", "-I", "-B", "-c",
             "import runpy, sys; sys.path.insert(0, '/submission'); "
             "sys.argv = ['/submission/main.py', *sys.argv[1:]]; "
             "runpy.run_path('/submission/main.py', run_name='__main__')", *step.arguments],
            stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ) as process:
            output = bytearray()
            deadline = time.monotonic() + 4
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    while time.monotonic() < deadline:
                        if not selector.select(max(0, deadline - time.monotonic())):
                            return False
                        chunk = process.stdout.read1(4096)
                        if not chunk:
                            return (
                                process.wait(timeout=max(0, deadline - time.monotonic())) == step.exit_code
                                and output == step.stdout.encode()
                            )
                        output.extend(chunk)
                        if len(output) > MAX_OUTPUT_BYTES:
                            return False
            except subprocess.TimeoutExpired:
                return False
            finally:
                if process.poll() is None:
                    process.kill()
    return False


def check(files: dict[str, str], requirements: tuple[Requirement, ...], image: str) -> dict[str, bool]:
    with tempfile.TemporaryDirectory(prefix="hooman-submission-") as directory:
        root = Path(directory)
        root.chmod(0o755)
        for name, source in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
            path.write_text(source, encoding="utf-8")
            path.chmod(0o644)
        results = {}
        for requirement in requirements:
            container = f"hooman-{uuid.uuid4().hex}"
            try:
                docker(
                    "run", "-d", "--pull", "never", "--name", container, "--network", "none",
                    "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                    "--pids-limit", "32", "--memory", "128m", "--cpus", "1",
                    "--user", "65534:65534", "--log-driver", "none",
                    "--tmpfs", "/work:size=8m,mode=1777,noexec,nosuid,nodev",
                    "--workdir", "/work", "--mount", f"type=bind,source={root},target=/submission,readonly",
                    image, "sleep", "120",
                )
                results[requirement.name] = all(matches(container, step) for step in requirement.steps)
            finally:
                subprocess.run(["docker", "rm", "-f", container], capture_output=True, timeout=15)
        return results
