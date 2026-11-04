"""Tokens mapped back to the text they came from."""

import functools
import itertools

import pytest

renderers = pytest.importorskip("renderers")
pytest.importorskip("transformers")

from delta_world.config import load
from delta_world.rl.tokens import char_ranges, token_role
from delta_world.simulator.masks import ENV_PREDICTABLE, ENV_TRIVIAL, ENV_UNPREDICTABLE


@functools.cache
def _tokenizer():
    try:
        return renderers.base.load_tokenizer(load().model.base)
    except OSError as e:
        pytest.skip(f"tokenizer unavailable: {e}")


@pytest.mark.parametrize("text", ["plain ascii | 42", "café — naïve ✓ 東京", "  leading and trailing  \n"])
def test_char_ranges_reproduce_the_text(text):
    tok = _tokenizer()
    ids = tok.encode(text, add_special_tokens=False)
    ranges = char_ranges(tok, ids, text)
    assert ranges is not None and len(ranges) == len(ids)
    assert "".join(text[s:e] for s, e in ranges) == text
    assert all(a[1] == b[0] for a, b in itertools.pairwise(ranges))


def test_a_token_takes_its_role_from_the_characters_it_covers():
    text = "abc def ghi"
    spans = [[0, 4, ENV_PREDICTABLE], [4, 8, ENV_TRIVIAL], [8, 11, ENV_UNPREDICTABLE]]
    starts = [span[0] for span in spans]
    assert token_role(text, spans, starts, 0, 3) == ENV_PREDICTABLE
    assert token_role(text, spans, starts, 4, 7) == ENV_TRIVIAL
    assert token_role(text, spans, starts, 2, 6) == ENV_TRIVIAL  # predictable only if all of it is
    assert token_role(text, spans, starts, 6, 10) == ENV_UNPREDICTABLE  # unpredictable if any is
    assert token_role(text, spans, starts, 3, 4) == ENV_TRIVIAL  # whitespace alone
