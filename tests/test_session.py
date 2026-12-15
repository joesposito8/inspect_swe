import os
import subprocess
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import pytest
from inspect_ai.event import InfoEvent, ModelEvent
from inspect_ai.log import transcript
from inspect_ai.log._transcript import Transcript, init_transcript
from inspect_ai.model import ModelUsage
from inspect_ai.util import (
    ExecResult,
    LimitExceededError,
    SandboxEnvironment,
    Store,
    store,
    token_limit,
)
from inspect_ai.util._limit import record_model_usage
from inspect_ai.util._store import init_subtask_store
from inspect_swe._util.model_event_sink import SessionEvents
from inspect_swe._util.sandbox import check_agent_launch_limits, resolve_sandbox_home
from inspect_swe._util.session import (
    find_session_files,
    missing_session_error,
    normalize_session_uuid,
    owned_session_id,
    validate_resume_session_id,
)

from tests.conftest import emit_model_event

SESSION_UUID = "18e430c0-c8b0-4370-bc9b-dc088173df61"


@pytest.mark.parametrize(
    ("normalize", "value", "expected"),
    [
        (normalize_session_uuid, SESSION_UUID.upper(), SESSION_UUID),
        (
            partial(normalize_session_uuid, compact=True),
            SESSION_UUID,
            SESSION_UUID.replace("-", ""),
        ),
        (
            partial(normalize_session_uuid, prefix="session_"),
            f"session_{SESSION_UUID.upper()}",
            f"session_{SESSION_UUID}",
        ),
        (
            partial(normalize_session_uuid, prefix="session-"),
            f"session-{SESSION_UUID.upper()}",
            f"session-{SESSION_UUID}",
        ),
    ],
)
def test_resume_session_id_keeps_native_form(
    normalize: Callable[[str], str], value: str, expected: str
) -> None:
    assert validate_resume_session_id(value, normalize=normalize) == expected


@pytest.mark.parametrize("value", ["", "../other", b"invalid", 123])
def test_resume_session_id_rejects_invalid_values(value: Any) -> None:
    with pytest.raises(ValueError, match="must be a valid native session ID"):
        validate_resume_session_id(value)


def test_resume_session_id_is_headless_only() -> None:
    assert validate_resume_session_id(None, headless=False) is None
    with pytest.raises(ValueError, match="only supported in headless mode"):
        validate_resume_session_id(SESSION_UUID, headless=False)


def test_owned_session_id_uses_only_the_requested_or_recorded_session() -> None:
    init_subtask_store(Store())
    store().set("same_agent", "owned")
    store().set("other_agent", "unrelated")
    assert owned_session_id("same_agent", False, "requested") == "requested"
    assert owned_session_id("same_agent", True, "requested") == "owned"
    assert owned_session_id("missing", True, "requested") == "requested"
    assert owned_session_id("missing", True, None) is None


def test_missing_session_error_names_the_missing_state() -> None:
    assert str(missing_session_error("Agent")) == (
        "Cannot resume Agent: no owned session ID."
    )
    assert str(missing_session_error("Agent", SESSION_UUID)) == (
        f"Cannot resume Agent: session {SESSION_UUID} is missing."
    )


def test_launch_events_carry_the_session_once_it_is_known() -> None:
    init_transcript(Transcript())
    sessions = SessionEvents("agent")
    assert emit_model_event(sessions, []).metadata is None
    sessions.begin_launch()
    early = emit_model_event(sessions, [])
    assert early.metadata is None
    sessions.record_session(SESSION_UUID)
    assert early.metadata == {"native_session_id": SESSION_UUID}
    stamped = {"native_session_id": SESSION_UUID}
    assert emit_model_event(sessions, []).metadata == stamped
    # recording the same session again, as a resumed launch's report does
    sessions.record_session(SESSION_UUID)
    assert [
        event.data
        for event in transcript().history.events_from(0)
        if isinstance(event, InfoEvent)
    ] == [{"session_id": SESSION_UUID}]
    assert [
        event.metadata
        for event in transcript().history.events_from(0)
        if isinstance(event, ModelEvent)
    ] == [None, stamped, stamped]
    sessions.end_launch()
    assert emit_model_event(sessions, []).metadata is None


def test_launch_with_a_known_session_records_it_on_opening() -> None:
    init_transcript(Transcript())
    sessions = SessionEvents("agent")
    sessions.begin_launch(SESSION_UUID)
    assert emit_model_event(sessions, []).metadata == {
        "native_session_id": SESSION_UUID
    }
    assert [
        event.data
        for event in transcript().history.events_from(0)
        if isinstance(event, InfoEvent)
    ] == [{"session_id": SESSION_UUID}]


@pytest.mark.parametrize(
    ("home", "detected", "expected"),
    [
        ("/caller", "/sandbox\n", "/caller"),
        ("", "/sandbox\n", "/sandbox"),
        (None, "", "/root"),
    ],
)
async def test_resolve_sandbox_home(
    home: str | None, detected: str, expected: str
) -> None:
    sandbox = create_autospec(SandboxEnvironment, instance=True)
    sandbox.exec.return_value = ExecResult(True, 0, detected, "")
    assert await resolve_sandbox_home(sandbox, "worker", home) == expected
    if home:
        sandbox.exec.assert_not_awaited()
    else:
        sandbox.exec.assert_awaited_once_with(
            ["bash", "-c", 'echo "$HOME"'], user="worker", cwd=None
        )


async def test_resolve_sandbox_home_raises_when_the_probe_fails() -> None:
    sandbox = create_autospec(SandboxEnvironment, instance=True)
    sandbox.exec.return_value = ExecResult(False, 1, "", "user lookup failed")
    with pytest.raises(RuntimeError, match="user lookup failed"):
        await resolve_sandbox_home(sandbox, "worker")


@pytest.mark.parametrize("inaccessible", [False, True], ids=["absent", "denied"])
async def test_session_search_distinguishes_missing_root_from_failed_inspection(
    tmp_path: Path, inaccessible: bool
) -> None:
    if inaccessible and os.geteuid() == 0:
        pytest.skip("root can traverse a mode-000 directory")
    parent = tmp_path / "parent"
    parent.mkdir()
    if inaccessible:
        parent.chmod(0)

    async def exec_local(cmd: list[str], *, user: str | None) -> ExecResult[str]:
        result = subprocess.run(cmd, text=True, capture_output=True, check=False)
        return ExecResult(
            result.returncode == 0, result.returncode, result.stdout, result.stderr
        )

    sandbox = create_autospec(SandboxEnvironment, instance=True)
    sandbox.exec.side_effect = exec_local
    try:
        if inaccessible:
            with pytest.raises(
                RuntimeError, match="failed to inspect sessions.*Permission denied"
            ):
                await find_session_files(
                    sandbox, "Test", str(parent / "sessions"), ["-print"], None
                )
        else:
            assert (
                await find_session_files(
                    sandbox, "Test", str(parent / "sessions"), ["-print"], None
                )
                == ""
            )
    finally:
        parent.chmod(0o700)


def test_agent_launch_limit_refuses_exact_exhaustion() -> None:
    with token_limit(1):
        check_agent_launch_limits()
        record_model_usage(ModelUsage(input_tokens=1, total_tokens=1))
        with pytest.raises(LimitExceededError, match="Token limit reached"):
            check_agent_launch_limits()
