# Copyright 2026 SK hynix Inc.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze-debug-log.py"
spec = importlib.util.spec_from_file_location("debug_analyzer", SCRIPT)
analyzer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyzer)


def event(kind, tick, prompt_id="p1", **extra):
    return {
        "schema_version": 1,
        "event_id": str(tick),
        "timestamp": f"2026-01-01T00:00:{tick:02d}+00:00",
        "event": kind,
        "plugin": "memflow",
        "source": "source",
        "session_id": "s",
        "prompt_id": prompt_id,
        **extra,
    }


def catalog(tick, prompt="p1", **extra):
    return event(
        "catalog",
        tick,
        prompt,
        text="<retrieved_skills/>",
        metadata_complete=True,
        score_kind="dense_cosine_similarity",
        skills=[{"id": "a", "name": "A", "rank": 1, "score": 0.8}],
        **extra,
    )


def call(tick, prompt="p2", **extra):
    return event(
        "read_skill_called",
        tick,
        prompt,
        skill_id="a",
        tool_use_id=f"call{tick}",
        **extra,
    )


def test_temporal_links_use_identity_and_display_actual_call_prompt():
    rows = [
        event("prompt", 1, prompt="same"),
        call(2, "p1"),
        catalog(3),
        event("prompt", 4, "p2", prompt="same"),
        catalog(5, "p2"),
        call(6, agent_id="subagent"),
        call(7, source="other"),
        call(8, session_id="other"),
        call(9, None),
        call(10, "unknown"),
    ]
    text = analyzer.render(rows)
    assert text.count("called later -> Prompt 2 [agent subagent] [call call6]") == 2
    assert "call2]" in text and "call7]" in text and "call8]" in text
    assert "Unattributed observations" in text
    assert "[call call9]" in text and "[call call10]" in text


def test_conflicting_prompt_ids_preserve_observations_without_guessing(tmp_path):
    rows = [
        event("prompt", 1, prompt="first distinct task"),
        catalog(2),
        call(3, "p1"),
        event("prompt", 4, prompt="second distinct task\x1b[2J"),
        catalog(5),
        call(6, "p1", agent_id="worker"),
    ]
    path = tmp_path / "session.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    text = analyzer.render(analyzer.load(path))
    assert "Ambiguous prompt ID [p1]: conflicting prompt observations" in text
    assert "first distinct task" in text
    assert "second distinct task\\u001b[2J" in text
    assert text.count("Catalog (memflow, dense cosine similarity)") == 2
    assert text.count("ambiguous prompt identity; linking skipped") == 2
    assert "ambiguous prompt ID [p1] [call call3]" in text
    assert "ambiguous prompt ID [p1] [agent worker] [call call6]" in text
    assert "called later" not in text and "no call observed" not in text
    assert "Prompt 1" not in text


def test_same_host_prompt_from_both_plugins_and_retries_stays_one_group(tmp_path):
    first = event("prompt", 1, prompt="same task")
    rows = [
        first,
        first,
        catalog(2),
        event("prompt", 3, prompt="same task", plugin="memflow-local"),
        catalog(4, plugin="memflow-local"),
        event("prompt", 5, prompt="same task"),
        call(6, "p1"),
        call(7, "p1", plugin="memflow-local"),
    ]
    path = tmp_path / "session.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    loaded = analyzer.load(path)
    assert len(loaded) == len(rows) - 1
    text = analyzer.render(loaded)
    assert text.count("same task") == 1
    assert "Ambiguous" not in text
    assert text.count("called later -> Prompt 1") == 2
    assert "[call call6]" in text and "[call call7]" in text


def test_ambiguous_calls_are_reported_without_hiding_known_links():
    rows = [
        event("prompt", 1, prompt="known task"),
        catalog(2),
        event("prompt", 3, "collision", prompt="first task"),
        call(4, "collision"),
        event("prompt", 5, "collision", prompt="second task"),
    ]
    text = analyzer.render(rows)
    assert "ambiguous prompt identity; linking skipped" in text
    assert "no call observed" not in text and "called later" not in text
    rows += [event("prompt", 6, "known", prompt="later task"), call(7, "known")]
    text = analyzer.render(rows)
    assert (
        "called later -> Prompt 3 [call call7]; "
        "ambiguous prompt identity; linking skipped"
    ) in text


def test_prompt_id_collision_is_scoped_to_its_session():
    rows = [
        event("prompt", 1, prompt="first task"),
        event("prompt", 2, prompt="second task"),
        event("prompt", 3, prompt="another session", session_id="other"),
        catalog(4, session_id="other"),
        call(5, "p1", session_id="other"),
    ]
    text = analyzer.render(rows).split("Session other\n", 1)[1]
    assert "Prompt 1 [p1]: another session" in text
    assert "called later -> Prompt 1 [call call5]" in text
    assert "ambiguous" not in text


def test_missing_prompt_ids_never_guess_and_equal_or_earlier_calls_do_not_match():
    rows = [
        event("prompt", 1, None, prompt="same"),
        event("prompt", 2, None, prompt="same"),
        catalog(3, None),
        call(4, None),
        event("prompt", 5, "p1", prompt="known"),
        call(6, "p1"),
        catalog(7),
        call(7, "p1"),
        catalog(8, source=None),
        call(9, "p1", source=None),
    ]
    text = analyzer.render(rows)
    assert "Prompt 1 [missing host prompt ID]" in text
    assert "Prompt 2 [missing host prompt ID]" in text
    # A later known-source invocation can mark only the known exposure at t=7.
    assert "called later" not in text
    assert text.count("no call observed") == 2
    assert text.count("unknown source; linking skipped") == 1


def test_unknown_sources_are_not_linked_or_reported_as_absent_calls():
    for plugin in ("memflow", "memflow-local"):
        rows = [
            event("prompt", 1, prompt="task", plugin=plugin),
            catalog(2, source=None, plugin=plugin),
            call(3, "p1", source=None, plugin=plugin),
            call(4, "p1", source="known", plugin=plugin),
        ]
        text = analyzer.render(rows)
        assert "unknown source; linking skipped" in text
        assert "no call observed" not in text and "called later" not in text
        assert "[call call3]" in text and "[call call4]" in text


@pytest.mark.parametrize("reason", ["retrieval_failed", "audit_write_failed"])
def test_failed_catalog_survives_loading_and_is_not_an_empty_catalog(tmp_path, reason):
    rows = [
        event("prompt", 1, prompt="task"),
        event("catalog_unavailable", 2, reason=reason),
    ]
    path = tmp_path / "session.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    loaded = analyzer.load(path)
    assert loaded == rows
    text = analyzer.render(loaded)
    assert f"unavailable ({reason})" in text
    assert "no catalog emitted" not in text and "observation missing" not in text


def test_malformed_failure_marker_does_not_hide_later_records(tmp_path, capsys):
    valid = [event("prompt", 2, prompt="task"), catalog(3)]
    bad = event(
        "catalog_unavailable", 1, reason="retrieval_failed", rendering_format=42
    )
    path = tmp_path / "session.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in [bad, *valid]))
    loaded = analyzer.load(path)
    assert loaded == valid
    assert "A [a]" in analyzer.render(loaded)
    assert "skipped malformed or unsupported record" in capsys.readouterr().err


def test_empty_unsupported_missing_and_incomplete_are_distinct():
    rows = []
    for i in range(1, 5):
        rows.append(event("prompt", i, str(i), prompt="task"))
    rows += [
        event(
            "catalog",
            5,
            "1",
            text="",
            skills=[],
            metadata_complete=True,
            score_kind="dense_cosine_similarity",
        ),
        event(
            "catalog_unavailable",
            6,
            "2",
            rendering_format="selected_skills_xml_v1",
            reason="non_catalog_rendering",
        ),
        event(
            "catalog",
            7,
            "3",
            text="catalog",
            skills=[],
            metadata_complete=False,
            score_kind="dense_cosine_similarity",
        ),
    ]
    text = analyzer.render(rows)
    assert text.count("no catalog emitted") == 1
    assert "unavailable (selected_skills_xml_v1, non_catalog_rendering)" in text
    assert "incomplete debug metadata" in text
    assert "observation missing" in text


def test_standalone_reader_preserves_inputs_deduplicates_and_escapes(tmp_path):
    path = tmp_path / "log.jsonl"
    prompt = event("prompt", 1, prompt="한글\nmultiline\x1b[2J\x00\u202e")
    invoked = call(3, "p1")
    rows = [
        prompt,
        catalog(2),
        invoked,
        invoked,
        {**invoked, "event_id": "duplicate"},
        {**prompt, "schema_version": 99},
    ]
    before = (
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
        + '\n{"truncated":\n'
        + json.dumps(event("prompt", 4, "p2", prompt="valid after damage"))
        + '\n{"tail":'
    ).encode()
    path.write_bytes(before)
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(SCRIPT), str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert path.read_bytes() == before
    assert result.stdout.count("    read_skill") == 1
    assert "한글\n    multiline\\u001b[2J\\u0000\\u202e" in result.stdout
    assert "valid after damage" in result.stdout
    assert result.stderr.count("Warning:") == 3


def test_unrepresentable_score_is_skipped_without_losing_later_records(tmp_path):
    bad = catalog(1)
    bad["skills"][0]["score"] = 10**400
    path = tmp_path / "session.jsonl"
    path.write_text(
        json.dumps(bad) + "\n" + json.dumps(event("prompt", 2, prompt="valid")) + "\n"
    )
    assert len(analyzer.load(path)) == 1
