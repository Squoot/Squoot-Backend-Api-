"""Audit N4: the client's trickled ICE candidates reach its call.

The iOS SDK sends the candidates it gathers after the offer as ``PATCH /webrtc/offer`` with the
offer's own headers and Pipecat's patch body (``{"pc_id", "candidates": [{"candidate", "sdp_mid",
"sdp_mline_index"}]}``). The route was POST-only, so every one was refused 405 and the call
connected only if the peer-reflexive path happened to work. The route now hands them to Pipecat's
``handle_patch_request`` for the call's CURRENT path, behind the same permission check as the
offer: a verified artifact (401 otherwise) of the call's own subject and session (403
``restart_not_permitted`` otherwise, consuming nothing, so the restart offer that used the same
artifact stays valid). A path that is gone, or replaced by a restart, is 410 ``call_ended``; a
malformed body is 400 ``bad_offer``; either way nothing is added.

Runs through the real app, its real routes, Pipecat's real request handler and Pipecat's own
connection class, with T-5's harness; only the connection's ``add_ice_candidate`` is recorded.
"""

from __future__ import annotations

import uuid
from typing import Any

import httpx
import pytest

from concierge.config import get_settings

from ._helpers import mint_test_artifact
from .test_vcr_t05_dead_path_signs import (
    _CALLER,
    _REAL_TIME,
    _Clock,
    _offer_sdp,
    _permission,
    _settle,
    _until,
    _VoiceApp,
)

_CANDIDATE = (
    "candidate:842163049 1 udp 1677729535 203.0.113.7 50000 typ srflx raddr 10.0.0.2 rport 50000 "
    "generation 0 ufrag abcd network-cost 999"
)


@pytest.fixture(autouse=True)
def _clear_settings_cache(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv("CONCIERGE_VOICE_GRACE_WINDOW_SECONDS", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _record_candidates(peer: Any) -> list[Any]:
    added: list[Any] = []

    async def _add(candidate: Any) -> None:
        added.append(candidate)

    peer.add_ice_candidate = _add
    return added


async def _patch(
    app: _VoiceApp, body: Any, *, headers: dict[str, str] | None = None
) -> httpx.Response:
    return await app.client.patch(
        "/webrtc/offer", json=body, headers=_permission() if headers is None else headers
    )


def _body(pc_id: str, *candidates: dict[str, Any]) -> dict[str, Any]:
    return {"pc_id": pc_id, "candidates": list(candidates)}


def _candidate(sdp: str = _CANDIDATE) -> dict[str, Any]:
    return {"candidate": sdp, "sdp_mid": "0", "sdp_mline_index": 0}


async def test_trickled_candidates_reach_the_calls_path(monkeypatch: pytest.MonkeyPatch) -> None:
    _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        added = _record_candidates(peer)

        response = await _patch(app, _body(peer.pc_id, _candidate(), _candidate("")))

        assert response.status_code == 200, response.text
        assert len(added) == 2
        assert (added[0].ip, added[0].port, added[0].type) == ("203.0.113.7", 50000, "srflx")
        assert (added[0].sdpMid, added[0].sdpMLineIndex) == ("0", 0)
        assert added[1] is None, "an empty candidate is end-of-candidates"
        app.assert_live("after a candidate patch")
    finally:
        await app.aclose()


async def test_a_restarts_own_permission_still_patches_its_new_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SDK patches with the headers of the offer it last sent: a restart's permission, already
    accepted once, still lets its candidates through to the new path."""
    _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        headers = _permission()
        body = {"sdp": await _offer_sdp(), "type": "offer", "pc_id": peer.pc_id, "restart_pc": True}
        restarted = await app.client.post("/webrtc/offer", json=body, headers=headers)
        assert restarted.status_code == 200, restarted.text
        assert peer.restarts == 1
        added = _record_candidates(peer)

        response = await _patch(
            app, _body(restarted.json()["pc_id"], _candidate()), headers=headers
        )

        assert response.status_code == 200, response.text
        assert len(added) == 1
    finally:
        await app.aclose()


async def test_a_patch_for_a_replaced_or_unknown_path_is_410(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        first_pc_id = peer.pc_id
        restarted = await app.post(pc_id=first_pc_id, restart=True)
        assert restarted.status_code == 200, restarted.text
        added = _record_candidates(peer)

        replaced = await _patch(app, _body(first_pc_id, _candidate()))
        unknown = await _patch(app, _body("SmallWebRTCConnection#0-unknown", _candidate()))

        assert (replaced.status_code, replaced.json()["detail"]) == (410, "call_ended")
        assert (unknown.status_code, unknown.json()["detail"]) == (410, "call_ended")
        assert added == []
    finally:
        await app.aclose()


async def test_a_patch_without_a_valid_permission_is_401(monkeypatch: pytest.MonkeyPatch) -> None:
    _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        added = _record_candidates(peer)

        response = await _patch(app, _body(peer.pc_id, _candidate()), headers={})

        assert response.status_code == 401
        assert added == []
    finally:
        await app.aclose()


@pytest.mark.parametrize(
    "headers",
    [_permission(subject="caller-2"), _permission(sid="lease-other")],
    ids=["another-subject", "another-session"],
)
async def test_a_patch_from_another_callers_permission_is_403(
    monkeypatch: pytest.MonkeyPatch, headers: dict[str, str]
) -> None:
    _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        added = _record_candidates(peer)

        response = await _patch(app, _body(peer.pc_id, _candidate()), headers=headers)

        assert (response.status_code, response.json()["detail"]) == (403, "restart_not_permitted")
        assert added == []
        app.assert_live("after a refused patch")
    finally:
        await app.aclose()


@pytest.mark.parametrize(
    "body",
    [
        "not an object",
        {"pc_id": "x"},
        {"pc_id": 1, "candidates": []},
        {"pc_id": "PC", "candidates": "candidate:1"},
        {"pc_id": "PC", "candidates": [{"candidate": 1, "sdp_mid": "0", "sdp_mline_index": 0}]},
        {"pc_id": "PC", "candidates": [{"candidate": "garbage", "sdp_mid": "0"}]},
        {"pc_id": "PC", "candidates": [{"candidate": _CANDIDATE}]},
        {"pc_id": "PC", "candidates": [{**_candidate(), "sdp_mline_index": "0"}]},
        {"pc_id": "PC", "candidates": [], "extra": True},
    ],
    ids=[
        "not-object",
        "no-candidates",
        "pc-id-not-string",
        "candidates-not-list",
        "candidate-not-string",
        "candidate-unparseable",
        "no-mid-or-index",
        "index-not-int",
        "unknown-key",
    ],
)
async def test_a_malformed_patch_is_400(monkeypatch: pytest.MonkeyPatch, body: Any) -> None:
    _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        added = _record_candidates(peer)
        if isinstance(body, dict) and body.get("pc_id") == "PC":
            body = {**body, "pc_id": peer.pc_id}

        response = await _patch(app, body)

        assert (response.status_code, response.json()["detail"]) == (400, "bad_offer")
        assert added == []
    finally:
        await app.aclose()


def _windowless_permission() -> dict[str, str]:
    """A permission with no ``sid``: a call outside any capacity window."""
    artifact = mint_test_artifact(
        subject=_CALLER, jti=uuid.uuid4().hex, now=_REAL_TIME(), expires_in=3600.0
    )
    return {"X-Voice-Permission": artifact}


async def test_a_windowless_permission_never_patches_a_windowless_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review follow-up: no ``sid`` on either side is not a match, as for a restart offer
    (``_check_restart_identity``); otherwise any windowless artifact of the subject could patch
    any of its windowless calls whose pc_id it knew."""
    _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        offer = {"sdp": await _offer_sdp(), "type": "offer"}
        answered = await app.client.post(
            "/webrtc/offer", json=offer, headers=_windowless_permission()
        )
        assert answered.status_code == 200, answered.text
        await _until(lambda: len(app.ran) == len(app.peers) == 1)
        await _settle()
        peer = app.peers[0]
        await peer.come_up()
        added = _record_candidates(peer)

        response = await _patch(
            app, _body(peer.pc_id, _candidate()), headers=_windowless_permission()
        )

        assert (response.status_code, response.json()["detail"]) == (403, "restart_not_permitted")
        assert added == []
    finally:
        await app.aclose()


async def test_a_path_takes_at_most_50_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review follow-up: a path takes 50 trickled candidates at most; a patch that would pass
    that is 400 ``too_many_candidates`` and adds none of its own. A restart's new path starts
    its own 50."""
    _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        added = _record_candidates(peer)

        oversized = await _patch(app, _body(peer.pc_id, *[_candidate()] * 51))
        first = await _patch(app, _body(peer.pc_id, *[_candidate()] * 40))
        over = await _patch(app, _body(peer.pc_id, *[_candidate()] * 11))
        rest = await _patch(app, _body(peer.pc_id, *[_candidate()] * 10))

        assert (oversized.status_code, oversized.json()["detail"]) == (400, "too_many_candidates")
        assert first.status_code == 200, first.text
        assert (over.status_code, over.json()["detail"]) == (400, "too_many_candidates")
        assert rest.status_code == 200, rest.text
        assert len(added) == 50

        restarted = await app.post(pc_id=peer.pc_id, restart=True)
        assert restarted.status_code == 200, restarted.text
        fresh = await _patch(app, _body(restarted.json()["pc_id"], _candidate()))
        assert fresh.status_code == 200, fresh.text
        assert len(added) == 51
    finally:
        await app.aclose()
