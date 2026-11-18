#!/usr/bin/env python3
# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

"""Inspect local MemFlow observations without importing MemFlow or changing logs."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import unicodedata
from datetime import datetime
from pathlib import Path


def safe(value: str, *, multiline: bool = False) -> str:
    return "".join(
        char
        if (multiline and char == "\n")
        or unicodedata.category(char)[0] != "C"
        and unicodedata.category(char) not in {"Zl", "Zp"}
        else f"\\u{ord(char):04x}"
        for char in value
    )


def default_root() -> Path:
    state = os.environ.get("XDG_STATE_HOME", "")
    base = (
        Path(state)
        if state and Path(state).is_absolute()
        else Path.home() / ".local/state"
    )
    return base / "memflow/debug"


def finite_score(value) -> bool:
    try:
        return type(value) in {int, float} and math.isfinite(value)
    except OverflowError:
        return False


def valid(record) -> bool:
    if (
        not isinstance(record, dict)
        or type(record.get("schema_version")) is not int
        or record["schema_version"] != 1
    ):
        return False
    if not all(
        isinstance(record.get(key), str) and record[key]
        for key in ("event_id", "timestamp", "session_id", "plugin")
    ):
        return False
    if any(
        record.get(key) is not None
        and (not isinstance(record[key], str) or not record[key])
        for key in ("prompt_id", "agent_id", "source")
    ):
        return False
    try:
        stamp = datetime.fromisoformat(record["timestamp"].replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            return False
    except ValueError:
        return False
    event = record.get("event")
    if event == "prompt":
        return isinstance(record.get("prompt"), str)
    if event == "read_skill_called":
        return (
            isinstance(record.get("skill_id"), str)
            and bool(record["skill_id"])
            and (
                record.get("tool_use_id") is None
                or isinstance(record["tool_use_id"], str)
                and bool(record["tool_use_id"])
            )
        )
    if event == "catalog_unavailable":
        if "rendering_format" in record and not isinstance(
            record["rendering_format"], str
        ):
            return False
        return record.get("reason") in ("retrieval_failed", "audit_write_failed") or (
            record.get("reason") == "non_catalog_rendering"
            and isinstance(record.get("rendering_format"), str)
        )
    if (
        event != "catalog"
        or not isinstance(record.get("text"), str)
        or not isinstance(record.get("skills"), list)
    ):
        return False
    if type(record.get("metadata_complete")) is not bool or record.get(
        "score_kind"
    ) not in ("dense_cosine_similarity", "hybrid_retrieval_score"):
        return False
    rows = record["skills"]
    return all(
        isinstance(row, dict)
        and isinstance(row.get("id"), str)
        and bool(row["id"])
        and isinstance(row.get("name"), str)
        and type(row.get("rank")) is int
        and row["rank"] == rank
        and finite_score(row.get("score"))
        for rank, row in enumerate(rows, 1)
    ) and len({row["id"] for row in rows}) == len(rows)


def scope(record) -> tuple:
    return record["session_id"], record["plugin"], record.get("source")


def load(path: Path) -> list[dict]:
    paths = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    records = []
    events = set()
    calls = set()
    for file in paths:
        try:
            with file.open("rb") as stream:
                for number, line in enumerate(stream, 1):
                    try:
                        record = json.loads(line)
                        if not line.endswith(b"\n") or not valid(record):
                            raise ValueError
                    except (ValueError, UnicodeError, RecursionError):
                        print(
                            f"Warning: skipped malformed or unsupported record at {safe(str(file))}:{number}",
                            file=sys.stderr,
                        )
                        continue
                    identity = (*scope(record), record["event_id"])
                    if identity in events:
                        continue
                    events.add(identity)
                    if record["event"] == "read_skill_called" and record.get(
                        "tool_use_id"
                    ):
                        call = (*scope(record), record["tool_use_id"])
                        if call in calls:
                            continue
                        calls.add(call)
                    records.append(record)
        except OSError:
            print(f"Warning: could not read {safe(str(file))}", file=sys.stderr)
    return records


def timestamp(record):
    return datetime.fromisoformat(record["timestamp"].replace("Z", "+00:00"))


def render(records: list[dict]) -> str:
    lines = []
    sessions: dict[str, list] = {}
    for record in records:
        sessions.setdefault(record["session_id"], []).append(record)
    for session, rows in sessions.items():
        lines.append(f"Session {safe(session)}")
        prompts = []
        by_id = {}
        for row in rows:
            if row["event"] != "prompt":
                continue
            prompt_id = row.get("prompt_id")
            if prompt_id and prompt_id in by_id:
                by_id[prompt_id]["prompts"].append(row)
                continue
            group = {
                "row": row,
                "prompts": [row],
                "number": len(prompts) + 1,
                "events": [],
            }
            prompts.append(group)
            if prompt_id:
                by_id[prompt_id] = group
        ambiguous = {
            prompt_id
            for prompt_id, group in by_id.items()
            if len({row["prompt"] for row in group["prompts"]}) > 1
        }
        unattributed = []
        for row in rows:
            if row["event"] == "prompt":
                continue
            group = by_id.get(row.get("prompt_id"))
            (group["events"] if group else unattributed).append(row)
        calls = [row for row in rows if row["event"] == "read_skill_called"]

        def label(call):
            prompt_id = call.get("prompt_id")
            group = by_id.get(prompt_id)
            if prompt_id in ambiguous:
                result = f"ambiguous prompt ID [{safe(prompt_id)}]"
            else:
                result = f"Prompt {group['number']}" if group else "unattributed"
            if call.get("agent_id"):
                result += f" [agent {safe(call['agent_id'])}]"
            if call.get("tool_use_id"):
                result += f" [call {safe(call['tool_use_id'])}]"
            return result

        def show(events):
            for row in events:
                plugin = safe(row["plugin"])
                if row["event"] == "catalog_unavailable":
                    reason = safe(row["reason"])
                    if row.get("rendering_format"):
                        reason = safe(row["rendering_format"]) + ", " + reason
                    lines.append(f"    Catalog ({plugin}): unavailable ({reason})")
                elif row["event"] == "catalog":
                    if not row["metadata_complete"]:
                        lines.append(
                            f"    Catalog ({plugin}): incomplete debug metadata; emitted text recorded"
                        )
                        continue
                    if not row["text"]:
                        lines.append(f"    Catalog ({plugin}): no catalog emitted")
                        continue
                    score_label = row["score_kind"].replace("_", " ")
                    lines.append(f"    Catalog ({plugin}, {score_label})")
                    for skill in row["skills"]:
                        matching_calls = [
                            call
                            for call in calls
                            if row.get("source")
                            and scope(call) == scope(row)
                            and row.get("prompt_id") in by_id
                            and call.get("prompt_id") in by_id
                            and call["skill_id"] == skill["id"]
                            and timestamp(call) > timestamp(row)
                        ]
                        later = [
                            call
                            for call in matching_calls
                            if row.get("prompt_id") not in ambiguous
                            and call.get("prompt_id") not in ambiguous
                        ]
                        status = (
                            "called later -> "
                            + ", ".join(label(call) for call in later)
                            if later
                            else "no call observed"
                        )
                        if row.get("prompt_id") in ambiguous or any(
                            call.get("prompt_id") in ambiguous
                            for call in matching_calls
                        ):
                            status = (status + "; " if later else "") + (
                                "ambiguous prompt identity; linking skipped"
                            )
                        elif not row.get("source"):
                            status = "unknown source; linking skipped"
                        lines.append(
                            f"      {skill['rank']}. {safe(skill['name'])} [{safe(skill['id'])}] ({skill['score']:.6g})  {status}"
                        )
                elif row["event"] == "read_skill_called":
                    lines.append(
                        f"    read_skill ({plugin}): {safe(row['skill_id'])} -> {label(row)}"
                    )

        for group in prompts:
            row = group["row"]
            prompt = safe(row["prompt"], multiline=True).replace("\n", "\n    ")
            identity = (
                safe(row["prompt_id"])
                if row.get("prompt_id")
                else "missing host prompt ID"
            )
            if row.get("prompt_id") in ambiguous:
                lines.append(
                    f"  Ambiguous prompt ID [{identity}]: conflicting prompt observations"
                )
                for observation in group["prompts"]:
                    text = safe(observation["prompt"], multiline=True).replace(
                        "\n", "\n      "
                    )
                    lines.append(
                        f"    Observed prompt ({safe(observation['plugin'])}, "
                        f"{safe(observation['timestamp'])}): {text}"
                    )
            else:
                lines.append(f"  Prompt {group['number']} [{identity}]: {prompt}")
            if not any(
                r["event"] in {"catalog", "catalog_unavailable"}
                for r in group["events"]
            ):
                lines.append("    Catalog: observation missing")
            show(group["events"])
        if unattributed:
            lines.append("  Unattributed observations")
            show(unattributed)
    return "\n".join(lines) + ("\n" if lines else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=default_root())
    args = parser.parse_args()
    print(render(load(args.path)), end="")


if __name__ == "__main__":
    main()
