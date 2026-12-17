"""The images ECS runs write their logs unbuffered.

Off a TTY, Python block-buffers stdout: uvicorn's access lines and anything else printed there reach
the log driver kilobytes late, or never if the task dies first. On 2026-10-08 the dev agents task
had logged nothing for 19 hours after startup while a voice call's brain stream dropped.
"""

from __future__ import annotations

import re
from pathlib import Path

DOCKERFILE = Path(__file__).resolve().parents[2] / "Dockerfile"


def _stages() -> dict[str, tuple[str, list[str]]]:
    """Each stage name -> (what it is built FROM, its ENV lines)."""
    stages: dict[str, tuple[str, list[str]]] = {}
    current: str | None = None
    for line in DOCKERFILE.read_text().splitlines():
        found = re.match(r"FROM\s+(?:--platform=\S+\s+)?(\S+)\s+AS\s+(\S+)", line)
        if found:
            current = found.group(2)
            stages[current] = (found.group(1), [])
        elif current is not None and line.startswith("ENV "):
            stages[current][1].append(line)
    return stages


def test_every_runtime_image_runs_python_unbuffered() -> None:
    stages = _stages()
    for target in ("api", "worker", "voice", "worker-lambda"):
        name = target
        while not any("PYTHONUNBUFFERED=1" in env for env in stages[name][1]):
            parent = stages[name][0]
            assert parent in stages, f"the {target} image never sets PYTHONUNBUFFERED=1"
            name = parent


# The Go voice gateway's brain client drops an idle connection after about this long (squoot_voice,
# owner decision 2026-10-30). The brain's own server must keep one longer.
GATEWAY_BRAIN_CLIENT_IDLE_SECONDS = 60


def _cmd(target: str) -> list[str]:
    """The ``CMD`` of a stage, as the exec-form argv ECS runs."""
    import json

    current: str | None = None
    for line in DOCKERFILE.read_text().splitlines():
        found = re.match(r"FROM\s+(?:--platform=\S+\s+)?(\S+)\s+AS\s+(\S+)", line)
        if found:
            current = found.group(2)
        elif current == target and line.startswith("CMD "):
            argv: list[str] = json.loads(line.removeprefix("CMD "))
            return argv
    raise AssertionError(f"the {target} stage has no CMD")


def test_the_api_server_keeps_idle_connections_longer_than_the_gateway_does() -> None:
    """brain-voice-warm-path FR-026: uvicorn closes an idle inbound connection after 5 s unless told
    otherwise. The gateway's next ``POST /v1/chat`` could then be written onto a connection the
    server had just closed, and Go does not retry a POST once it is written. Read the way uvicorn
    itself reads its command line, so a flag it does not know would fail here, not on ECS."""
    import uvicorn

    argv = _cmd("api")
    assert argv[0] == "uvicorn"
    params = uvicorn.main.make_context("uvicorn", argv[1:]).params
    assert params["app"] == "concierge.api:app"
    assert params["timeout_keep_alive"] == 120
    assert params["timeout_keep_alive"] > GATEWAY_BRAIN_CLIENT_IDLE_SECONDS


# --- worker-lambda: the proactive worker as a Lambda image (concierge-agent-parity T2.8) -------


def _entrypoint(target: str) -> list[str]:
    import json

    current: str | None = None
    for line in DOCKERFILE.read_text().splitlines():
        found = re.match(r"FROM\s+(?:--platform=\S+\s+)?(\S+)\s+AS\s+(\S+)", line)
        if found:
            current = found.group(2)
        elif current == target and line.startswith("ENTRYPOINT "):
            argv: list[str] = json.loads(line.removeprefix("ENTRYPOINT "))
            return argv
    raise AssertionError(f"the {target} stage has no ENTRYPOINT")


def _runs(stage: str) -> list[str]:
    current: str | None = None
    runs: list[str] = []
    for line in DOCKERFILE.read_text().splitlines():
        found = re.match(r"FROM\s+(?:--platform=\S+\s+)?(\S+)\s+AS\s+(\S+)", line)
        if found:
            current = found.group(2)
        elif current == stage and line.startswith("RUN "):
            runs.append(line)
    return runs


def test_the_worker_lambda_image_runs_the_handler_through_the_runtime_interface_client() -> None:
    """ADR-0015: the Lambda image's CMD names a handler that exists and is callable, behind the
    Runtime Interface Client, and the image is unbuffered like the ECS ones."""
    import importlib

    assert _entrypoint("worker-lambda") == ["python", "-m", "awslambdaric"]
    (handler_path,) = _cmd("worker-lambda")
    module_name, _, attr = handler_path.rpartition(".")
    assert callable(getattr(importlib.import_module(module_name), attr))
    stages = _stages()
    assert any("PYTHONUNBUFFERED=1" in env for env in stages["worker-lambda"][1])


def test_awslambdaric_is_an_extra_installed_only_in_the_lambda_image() -> None:
    import tomllib

    pyproject = tomllib.loads((DOCKERFILE.parent / "pyproject.toml").read_text())
    assert not any("awslambdaric" in dep for dep in pyproject["project"]["dependencies"])
    assert any(
        dep.startswith("awslambdaric")
        for dep in pyproject["project"]["optional-dependencies"]["lambda"]
    )
    with_extra = [
        stage for stage in _stages() if any("--extra lambda" in run for run in _runs(stage))
    ]
    assert with_extra == ["worker-lambda-build"]
    assert _stages()["worker-lambda-build"][0] == "base-build"  # the same locked base deps
    assert all("--frozen" in run for run in _runs("worker-lambda-build"))


def test_the_ecs_targets_are_unchanged() -> None:
    assert _cmd("worker") == ["python", "-m", "concierge.worker"]
    assert _cmd("api")[:2] == ["uvicorn", "concierge.api:app"]
    assert _cmd("voice")[:2] == ["uvicorn", "concierge.transport.runner:app"]


def test_the_deploy_workflow_publishes_the_lambda_image() -> None:
    workflow = (DOCKERFILE.parent / ".github" / "workflows" / "deploy.yml").read_text()
    assert re.search(r"- target: worker-lambda\n\s+repo: squoot/agents\n", workflow)
    assert "--provenance=false" in workflow  # Lambda refuses an OCI index manifest
