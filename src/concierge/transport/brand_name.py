"""The brand word, spelled right in the caller's transcript (2026-10-21).

The caller's transcript comes from the transcription model (``gpt-4o-transcribe``), not the model
that talks, and it does not know the word "Squoot": "Hey Squoot" came back as "Hey squid", "hey
scoot" or "hey squad". That text is what the app's chat shows as the caller's words, what
``submit_gate_answer`` sends the gate, and what each delegation sends the brain beside the agent's
request (``caller_words``). :func:`fix_brand_name` rewrites it once, where the vendor's transcript
enters this service (``ConciergeRealtimeLLMService.handle_evt_input_audio_transcription_completed``),
so every reader gets the same words.

**Two kinds of mishearing.** A spelling that is no English word (``sqoot``, ``skoot``) is the brand
wherever it stands, and so is ``scoot``: with the prompt on, it is what the model writes for the
brand, and "Scoot" mid-turn was left on screen (dev 2026-10-27). Any other real word (``squid``,
``squad``, ``scout``) is the brand only where the caller is addressing the assistant: after a
greeting ("Hey squid"), alone at the start of the turn ("Squad, book me in"), or after a comma at
its end ("thanks, scout"). Anywhere else it stays what the caller said: "I want a squat class" is
not a booking for Squoot.

**One word for one word.** A rewrite never changes how many words a turn has, which the confirm
gate reads (``brain/graph.py``), and "Squoot" is no word the gate takes as a yes, so a rewritten
turn can never become a consent.

**A backstop to the transcription prompt.** Since 2026-10-27 the prompt is the word alone
(``voice_realtime_input_transcription_prompt``): "Hey Squoot" came back as "He is gut.", a split no
list of mishearings foresees. The prompt makes the right spelling likelier, not certain; this
rewrite still catches the mishearings above. A longer prompt was returned as the caller's words on
silence (dev 2026-10-14); a one-word echo is dropped whole (``realtime.py`` R9).
"""

from __future__ import annotations

import re

__all__ = ["BRAND", "fix_brand_name"]

BRAND = "Squoot"

_ANYWHERE = re.compile(
    r"\b(?:squoot|sqoot|squoote|squute|skoot|skute|squut|scoot)\b", re.IGNORECASE
)
"""Spellings that are the brand wherever they stand, in any case: no English word, or "scoot",
which is what the model writes for the brand once the prompt names it (dev 2026-10-27), and a verb
no caller says to a booking assistant."""

_HEARD_AS = r"(?:squid|squad|squat|scout|screw)"
"""Real words the brand was heard as: the brand only where the caller addresses the assistant."""

_GREETING = r"(?:hey|hi|hello|hiya|ok|okay|yo|thanks|thank\s+you|cheers)"

_ADDRESSED = (
    # After a greeting: "Hey squid", "hey, scoot", "thank you scout".
    re.compile(rf"(\b{_GREETING}[\s,!.]+){_HEARD_AS}\b", re.IGNORECASE),
    # Alone at the start of the turn: "Squad, book me in", "Squid."
    re.compile(rf"^(\W*){_HEARD_AS}\b(?=\s*(?:[,!.?]|$))", re.IGNORECASE),
    # After a comma at the end of the turn: "That's all, scoot."
    re.compile(rf"(,\s*){_HEARD_AS}\b(?=[\s.!?]*$)", re.IGNORECASE),
)


def fix_brand_name(text: str) -> str:
    """``text`` with each mishearing of the brand word spelled :data:`BRAND`, and nothing else
    changed."""
    text = _ANYWHERE.sub(BRAND, text)
    for addressed in _ADDRESSED:
        text = addressed.sub(rf"\g<1>{BRAND}", text)
    return text
