"""Inspect live or completed experiment status."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs/serious_experiment"),
    )
    args = parser.parse_args()
    status_path = args.run_dir / "status.json"
    records_path = args.run_dir / "epochs.jsonl"
    if not status_path.exists():
        raise SystemExit(f"no status file found: {status_path}")

    status = json.loads(status_path.read_text(encoding="utf-8"))
    print(f"state={status.get('state')}")
    print(f"phase={status.get('phase')}")
    print(f"epoch={status.get('epoch')}/{status.get('epochs_total')}")
    print(f"progress_percent={status.get('progress_percent')}")
    print(f"updated_utc={status.get('updated_utc', 'unknown')}")
    print(f"elapsed_seconds={status.get('elapsed_seconds', 0):.2f}")
    if status.get("state") == "running":
        print("recovery=run was not marked completed; inspect epochs.jsonl")
    elif status.get("state") == "completed":
        print("recovery=clean completion")
    if records_path.exists():
        records = [
            json.loads(line)
            for line in records_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        print(f"record_count={len(records)}")
        if records:
            print(f"last_event={records[-1]['event']}")


if __name__ == "__main__":
    main()
