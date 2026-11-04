"""Mapping tokens back to the text they came from, for ECHO's masks and held-out scoring."""

import bisect
from typing import Any

from delta_world.simulator.masks import ENV_PREDICTABLE, ENV_TRIVIAL, ENV_UNPREDICTABLE


def char_ranges(tokenizer: Any, ids: list[int], text: str) -> list[tuple[int, int]] | None:
    """The [start, end) characters of `text` each token covers, or None if the tokens do not
    decode to `text` give or take whitespace on either side. That whitespace is template
    scaffold a body token absorbed: BPE merges a body's last character with the newline the
    template adds after it (`.` + `\n`), and the renderer counts the merged token as content.
    Ranges are clipped to `text`. A character split over several tokens (a multi-byte one under
    byte-level BPE) belongs to the token that completes it; the others are empty."""
    def decode(chunk: list[int]) -> str:
        return tokenizer.decode(chunk, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    full = decode(ids)
    pieces = [decode([i]) for i in ids]
    ranges, pos = [], 0
    if "".join(pieces) == full:
        for piece in pieces:
            ranges.append((pos, pos + len(piece)))
            pos += len(piece)
    else:
        start = 0
        for k in range(len(ids)):
            piece = decode(ids[start:k + 1])
            if piece.endswith("\ufffd") and k + 1 < len(ids):
                continue  # an incomplete character: wait for the token that completes it
            ranges += [(pos, pos)] * (k - start) + [(pos, pos + len(piece))]
            pos += len(piece)
            start = k + 1
        if pos != len(full):
            return None
    offset = full.find(text) if text else 0
    if offset < 0 or full[:offset].strip() or full[offset + len(text):].strip():
        return None
    stop = offset + len(text)
    return [(min(max(a, offset), stop) - offset, min(max(b, offset), stop) - offset) for a, b in ranges]


def token_role(text: str, spans: list, starts: list[int], start: int, end: int) -> str:
    """A token's role from the characters it covers, whitespace aside: predictable only if all
    of them are, unpredictable if any is, otherwise trivial. Whitespace-only and empty tokens
    are trivial. `spans` partition the text in order; `starts` are their start offsets."""
    chars = [i for i in range(start, end) if not text[i].isspace()]
    if not chars:
        return ENV_TRIVIAL
    found = {spans[bisect.bisect_right(starts, i) - 1][2] if spans else ENV_TRIVIAL for i in chars}
    if found == {ENV_PREDICTABLE}:
        return ENV_PREDICTABLE
    return ENV_UNPREDICTABLE if ENV_UNPREDICTABLE in found else ENV_TRIVIAL
