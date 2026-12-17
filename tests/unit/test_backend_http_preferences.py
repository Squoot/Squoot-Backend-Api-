"""The HTTP half of learned preferences (concierge-agent-parity FR-049, TC-071): ``HttpBackend``
against ``companions/contracts.md`` § 9, through a recording transport. Not live: Go ships the
routes in plan T5.12.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest

from concierge.tools.backend import BackendError, PreferenceLimitReached, PreferenceRefused
from concierge.tools.backend_http import CONCIERGE_PREFERENCES_PATH, HttpBackend
from concierge.tools.contracts import PreferenceKind
from concierge.tools.principal import Principal

BASE = "http://squoot-be.squoot.local:8080"
USER = Principal(user_id="u1-secret-id", access_token="tok")


class Transport:
    """Answers each request with the next scripted ``(status, body)``, or raises it."""

    def __init__(self, *answers: tuple[int, Any] | Exception) -> None:
        self.answers = list(answers)
        self.requests: list[dict[str, Any]] = []

    async def request(self, method: str, url: str, **kwargs: Any) -> tuple[int, bytes]:
        self.requests.append({"method": method, "url": url, **kwargs})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        status, body = answer
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        return status, raw


def _http(transport: Transport) -> HttpBackend:
    return HttpBackend(base_url=BASE, transport=transport)


def _row(pref_id: str, kind: Any, value: str, stated: str, **extra: Any) -> dict[str, Any]:
    return {"id": pref_id, "kind": kind, "value": value, "stated_at": stated, **extra}


async def test_list_reads_the_callers_own_on_their_bearer_newest_first() -> None:
    transport = Transport(
        (
            200,
            {
                "items": [
                    _row("p1", "time_of_day", "mornings", "2026-12-01T09:00:00Z"),
                    _row("p2", 2, "only with Marcus", "2026-12-10T09:00:00Z", source_session="s"),
                    _row("p3", "mood", "sunny", "2026-12-11T09:00:00Z"),  # unknown kind: left out
                    {"id": "p4"},  # unreadable: left out
                ]
            },
        )
    )
    saved = await _http(transport).concierge_preferences(USER)
    assert [(p.id, p.kind, p.value) for p in saved] == [
        ("p2", PreferenceKind.STAFF, "only with Marcus"),
        ("p1", PreferenceKind.TIME_OF_DAY, "mornings"),
    ]
    assert saved[0].source_session == "s"
    [request] = transport.requests
    assert request["method"] == "GET"
    assert request["url"] == BASE + CONCIERGE_PREFERENCES_PATH
    assert request["headers"]["Authorization"] == "Bearer tok"
    assert USER.user_id not in json.dumps(request, default=str)  # the token's subject, no id


async def test_a_list_that_is_not_a_list_raises() -> None:
    with pytest.raises(BackendError):
        await _http(Transport((200, {"items": {"nope": 1}}))).concierge_preferences(USER)


async def test_save_posts_kind_by_name_value_and_session() -> None:
    row = _row("p9", "time_of_day", "mornings", "2026-12-11T09:00:00Z", source_session="s1")
    transport = Transport((201, row))
    saved = await _http(transport).save_concierge_preference(
        USER, PreferenceKind.TIME_OF_DAY, "mornings", source_session="s1"
    )
    assert (saved.id, saved.kind, saved.value) == ("p9", PreferenceKind.TIME_OF_DAY, "mornings")
    assert saved.stated_at == datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
    [request] = transport.requests
    assert request["method"] == "POST" and request["url"] == BASE + CONCIERGE_PREFERENCES_PATH
    assert request["json"] == {"kind": "time_of_day", "value": "mornings", "source_session": "s1"}
    assert USER.user_id not in json.dumps(request, default=str)


async def test_a_save_with_no_answer_is_sent_once_more_with_the_same_body() -> None:
    row = _row("p9", "note", "no small talk", "2026-12-11T09:00:00Z")
    transport = Transport(TimeoutError("slow"), (200, row))
    saved = await _http(transport).save_concierge_preference(
        USER, PreferenceKind.NOTE, "no small talk"
    )
    assert saved.id == "p9"
    assert len(transport.requests) == 2
    assert transport.requests[0]["json"] == transport.requests[1]["json"]


@pytest.mark.parametrize(
    ("status", "code", "raised"),
    [
        (409, "preference_limit", PreferenceLimitReached),
        (422, "invalid_preference", PreferenceRefused),
    ],
)
async def test_save_refusals_map_to_sentences_never_the_backends_text(
    status: int, code: str, raised: type[Exception]
) -> None:
    transport = Transport((status, {"error": "internal detail xyz", "code": code}))
    with pytest.raises(raised) as refused:
        await _http(transport).save_concierge_preference(USER, PreferenceKind.NOTE, "x")
    assert "internal detail xyz" not in str(refused.value)
    assert str(refused.value).startswith("Not saved")
    assert len(transport.requests) == 1  # an answered refusal is never retried


async def test_no_credential_sends_nothing() -> None:
    transport = Transport()
    with pytest.raises(BackendError):
        await _http(transport).save_concierge_preference(
            Principal(user_id="u1"), PreferenceKind.NOTE, "x"
        )
    assert transport.requests == []


async def test_delete_one_by_its_id_and_a_404_is_already_gone() -> None:
    transport = Transport((204, b""), (404, {"error": "not found", "code": "not_found"}))
    backend = _http(transport)
    await backend.delete_concierge_preference(USER, "p/1")
    await backend.delete_concierge_preference(USER, "p2")
    assert [r["method"] for r in transport.requests] == ["DELETE", "DELETE"]
    assert transport.requests[0]["url"] == BASE + CONCIERGE_PREFERENCES_PATH + "/p%2F1"


async def test_delete_all_answers_the_count() -> None:
    transport = Transport((200, {"deleted": 3}))
    assert await _http(transport).delete_concierge_preferences(USER) == 3
    [request] = transport.requests
    assert request["method"] == "DELETE" and request["url"] == BASE + CONCIERGE_PREFERENCES_PATH


async def test_a_delete_all_with_no_answer_is_sent_once_more() -> None:
    transport = Transport(TimeoutError("slow"), (200, {"deleted": 0}))
    assert await _http(transport).delete_concierge_preferences(USER) == 0
    assert [r["method"] for r in transport.requests] == ["DELETE", "DELETE"]
