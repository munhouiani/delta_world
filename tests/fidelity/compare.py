"""The fidelity diff: the golden capture against a local one, field by field.

Every difference must match a label in `labels.json` (tests/test_fidelity.py):

- emulate: real behaviour the simulator can reproduce; the shim should implement it;
- template: differs but carries no task-relevant information;
- gap: differs and can't be reproduced; expect it in the sim-to-real result.

A difference path is `<scenario>/<step>:<field>`, e.g. `b_merge/history:row[0].operationMetrics.numTargetFilesAdded`.
History rows are aligned oldest first, after dropping the real workspace's auto-compaction
commits, which count as one difference (`:auto_compaction`), so an extra commit does not
misalign the rest.
"""

import fnmatch
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LABELS = Path(__file__).parent / "labels.json"
LABEL_KINDS = ("emulate", "template", "gap")


@dataclass(frozen=True)
class Diff:
    path: str
    real: Any
    local: Any


@dataclass(frozen=True)
class Label:
    pattern: str
    label: str
    note: str


def load_labels(path: Path = LABELS) -> list[Label]:
    labels = [Label(**entry) for entry in json.loads(path.read_text())]
    bad = [entry for entry in labels if entry.label not in LABEL_KINDS]
    if bad:
        raise ValueError(f"unknown labels: {bad}")
    return labels


def matches(diff: Diff, label: Label) -> bool:
    """Patterns are fnmatch globs, where `row[*]` stands for any row (in fnmatch itself, `[*]`
    would match a literal asterisk)."""
    return fnmatch.fnmatchcase(_rows(diff.path), _rows(label.pattern))


def label_of(diff: Diff, labels: list[Label]) -> Label | None:
    """The first label that matches."""
    return next((entry for entry in labels if matches(diff, entry)), None)


def _rows(text: str) -> str:
    return re.sub(r"\[(?:\d+|\*)\]", "#", text)


def diff_capture(golden: Path, local: Path) -> list[Diff]:
    diffs = []
    for real_file in sorted(golden.glob("*.json")):
        name = real_file.stem
        local_file = local / real_file.name
        if not local_file.exists():
            diffs.append(Diff(f"{name}/*:missing", "captured", None))
            continue
        real_steps = {s["step"]: s for s in json.loads(real_file.read_text())["steps"]}
        local_steps = {s["step"]: s for s in json.loads(local_file.read_text())["steps"]}
        for step, real in real_steps.items():
            diffs += _diff_step(f"{name}/{step}", real, local_steps.get(step))
    return diffs


def _diff_step(at: str, real: dict, local: dict | None) -> list[Diff]:
    if local is None:
        return [Diff(f"{at}:missing", "captured", None)]
    if real["ok"] != local["ok"]:
        return [Diff(f"{at}:status", _outcome(real), _outcome(local))]
    if not real["ok"]:
        return [
            Diff(f"{at}:error.{key}", real["error"][key], local["error"][key])
            for key in ("condition", "sqlstate", "message")
            if real["error"][key] != local["error"][key]
        ]
    if "stdout" in real:
        return [Diff(f"{at}:stdout", real["stdout"], local["stdout"])] if real["stdout"] != local["stdout"] else []
    diffs = []
    if real["columns"] != local["columns"]:
        diffs.append(Diff(f"{at}:columns", real["columns"], local["columns"]))
    real_rows, local_rows = real["rows"], local["rows"]
    if "operation" in real["columns"] and "version" in real["columns"]:
        auto = [r for r in real_rows if (r.get("operationParameters") or {}).get("auto") == "true"]
        if auto:
            diffs.append(Diff(f"{at}:auto_compaction", len(auto), 0))
            real_rows = [r for r in real_rows if r not in auto]
        # Oldest first, so a commit only one side has (e.g. a DELETE matching no rows) shows up
        # at the end instead of shifting every row before it.
        real_rows = sorted(real_rows, key=lambda r: int(r["version"]))
        local_rows = sorted(local_rows, key=lambda r: int(r["version"]))
    if len(real_rows) != len(local_rows):
        diffs.append(Diff(f"{at}:rowcount", len(real_rows), len(local_rows)))
    common = [c for c in real["columns"] if c in local["columns"]]
    for i, (r, l) in enumerate(zip(real_rows, local_rows)):
        for column in common:
            diffs += _diff_value(f"{at}:row[{i}].{column}", r.get(column), l.get(column))
    return diffs


def _diff_value(at: str, real: Any, local: Any) -> list[Diff]:
    if isinstance(real, dict) and isinstance(local, dict):
        out = []
        for key in sorted(set(real) | set(local)):
            out += _diff_value(f"{at}.{key}", real.get(key, "<absent>"), local.get(key, "<absent>"))
        return out
    return [] if real == local else [Diff(at, real, local)]


def _outcome(step: dict) -> str:
    return "ok" if step["ok"] else step["error"]["condition"]
