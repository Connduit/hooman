"""Optional device-wide VRAM sampling for a local model endpoint."""

import csv
import subprocess
from threading import Event, Thread


def _memory() -> dict[str, int]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=3, check=True,
    )
    return {index.strip(): int(used) for index, used in csv.reader(result.stdout.splitlines())}


class GpuSampler:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.baseline: dict[str, int] = {}
        self.peak: dict[str, int] = {}
        self.stop = Event()
        self.thread: Thread | None = None

    def _sample(self) -> None:
        try:
            for index, used in _memory().items():
                self.peak[index] = max(used, self.peak.get(index, 0))
        except (OSError, ValueError, subprocess.SubprocessError):
            return

    def _loop(self) -> None:
        while not self.stop.wait(0.2):
            self._sample()

    def __enter__(self):
        if self.enabled:
            self._sample()
            self.baseline = self.peak.copy()
            if self.baseline:
                self.thread = Thread(target=self._loop, daemon=True)
                self.thread.start()
        return self

    def __exit__(self, *_):
        if self.thread is not None:
            self.stop.set()
            self.thread.join()
            self._sample()

    def report(self) -> dict[str, dict[str, int]] | None:
        if not self.baseline:
            return None
        return {
            "baseline_by_device": self.baseline,
            "peak_by_device": self.peak,
        }
