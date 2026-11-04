"""Incremental PII redaction for streamed text.

Why a plain per-chunk regex is not enough: PII is routinely split across chunks
("john@ex" + "ample.com"). The redactor therefore keeps a *holdback buffer*: after each
chunk it releases everything that can no longer become part of a match and keeps only the
trailing text that still could. That tail is bounded, so memory stays O(1) in response
length, and everything before it goes out immediately.

What can still grow into a match, i.e. what is held back:
  * a trailing run of e-mail characters, optionally followed by "@domain..."  (cap: 320 chars,
    the RFC length of an address)
  * a trailing run of digits separated by single spaces/dashes (SSN / card prefix; cap: 40)
Complete matches that touch the end of the buffer are inside those runs, so they are held too
(they might still extend: "a@b.co" -> "a@b.com").

Each feed() costs O(len(chunk) + held tail), not O(total stream).
"""

from __future__ import annotations

import re

REPLACEMENT = "[REDACTED]"

EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
SSN = r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"
CARD = r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)"  # 13-19 digits; validated with Luhn below

_PII = re.compile(rf"(?P<email>{EMAIL})|(?P<ssn>{SSN})|(?P<card>{CARD})")
_EMAIL_TAIL = re.compile(r"[A-Za-z0-9._%+-]+(?:@[A-Za-z0-9.-]*)?\Z")
_DIGIT_TAIL = re.compile(r"\d(?:[ -]?\d)*[ -]?\Z")


def luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = ord(ch) - 48
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


_DIGIT_GROUP = re.compile(r"\d+")


def _redact_card_run(run: str, replacement: str) -> str:
    """Redact Luhn-valid card numbers inside a digit run such as "4111 1111 1111 1111 9".

    Candidates are unions of whole digit groups (split on the space/dash separators) holding
    13-19 digits, so a real card next to a stray digit group is still caught, while a random
    invalid number is not chewed up by sliding sub-windows (which hit Luhn by chance).
    """
    groups = [(m.start(), m.end()) for m in _DIGIT_GROUP.finditer(run)]
    out: list[str] = []
    pos = 0
    i = 0
    while i < len(groups):
        hit = None
        for j in range(len(groups), i, -1):  # longest candidate first
            digits = "".join(run[s:e] for s, e in groups[i:j])
            if 13 <= len(digits) <= 19 and luhn_ok(digits):
                hit = j
                break
        if hit is None:
            i += 1
            continue
        out.append(run[pos : groups[i][0]])
        out.append(replacement)
        pos = groups[hit - 1][1]
        i = hit
    out.append(run[pos:])
    return "".join(out)


class StreamRedactor:
    def __init__(
        self,
        replacement: str = REPLACEMENT,
        *,
        max_email_hold: int = 320,
        max_digit_hold: int = 40,
    ) -> None:
        self._replacement = replacement
        self._max_email_hold = max_email_hold
        self._max_digit_hold = max_digit_hold
        self._buf = ""
        self.max_pending = 0  # high-water mark of held text, for tests / metrics

    @property
    def pending(self) -> int:
        return len(self._buf)

    # ------------------------------------------------------------------ public API

    def feed(self, text: str) -> str:
        """Add a chunk; return the text that is now safe to send downstream."""
        if not text:
            return ""
        buf = self._buf + text
        hold = self._hold_start(buf)

        matches = list(_PII.finditer(buf))
        # A complete match must never be cut in two by the release boundary.
        for m in matches:
            if m.start() < hold < m.end():
                hold = m.start()

        out = self._apply(buf, matches, hold)
        self._buf = buf[hold:]
        self.max_pending = max(self.max_pending, len(self._buf))
        return out

    def flush(self) -> str:
        """End of stream: nothing more can arrive, so redact and release the tail."""
        buf, self._buf = self._buf, ""
        if not buf:
            return ""
        return self._apply(buf, list(_PII.finditer(buf)), len(buf))

    # ------------------------------------------------------------------ internals

    def _hold_start(self, buf: str) -> int:
        n = len(buf)
        start = n
        m = _EMAIL_TAIL.search(buf, max(0, n - self._max_email_hold - 1))
        if m:
            start = min(start, max(m.start(), n - self._max_email_hold))
        m = _DIGIT_TAIL.search(buf, max(0, n - self._max_digit_hold - 1))
        if m:
            start = min(start, max(m.start(), n - self._max_digit_hold))
        return start

    def _apply(self, buf: str, matches: list[re.Match[str]], limit: int) -> str:
        out: list[str] = []
        pos = 0
        for m in matches:
            if m.end() > limit:
                break
            out.append(buf[pos : m.start()])
            if m.lastgroup == "card":
                out.append(_redact_card_run(m.group(), self._replacement))
            else:
                out.append(self._replacement)
            pos = m.end()
        out.append(buf[pos:limit])
        return "".join(out)
