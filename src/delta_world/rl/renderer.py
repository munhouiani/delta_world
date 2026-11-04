"""SQL-safe tool-call parsing for Nemotron 3.

The stock XML parser at renderers@5d870d8 mis-parses SQL that contains its own delimiters, and
reports status OK while doing it:
- a value stops at the first `</parameter>`, so `SELECT '</parameter>'` comes back as `SELECT '`;
- `</tool_call>` inside an argument encodes to the call-closing special token, and the call
  parses as `run_sql({})`;
- every value is `.strip()`ped, which breaks indentation-sensitive `run_python` code.

This renderer re-parses the tool-call blocks so those cases round-trip byte-identically. Selected
by `model.renderer` in config.yaml.
"""

import re
from dataclasses import replace
from typing import Literal

from renderers.base import ParsedToolCall, ToolCallParseStatus
from renderers.configs import Nemotron3RendererConfig
from renderers.nemotron3 import Nemotron3Renderer
from renderers.parsing import _build_param_type_index, _coerce_arg_value

_CALL = re.compile(r"\s*<function=([^>\n]+)>\n(.*)</function>\s*", re.DOTALL)


def _arguments(body: str, schema: dict) -> dict:
    names = "|".join(map(re.escape, schema)) or r"[^>\n]+"
    # A value ends at the </parameter> followed by the next declared parameter or the end of the
    # call, and only the template's one framing newline on each side is removed.
    param = re.compile(
        rf"<parameter=({names})>\n?(.*?)\n?</parameter>\s*(?=<parameter=(?:{names})>|\Z)",
        re.DOTALL,
    )
    return {m[1]: _coerce_arg_value(m[2], schema.get(m[1]))[0] for m in param.finditer(body)}


def parse_xml_tool_calls(tokenizer, ids, start, tc_id, tc_end_id, tools) -> list[ParsedToolCall]:
    index = _build_param_type_index(tools)
    required = {
        t["function"]["name"]: set(t["function"]["parameters"].get("required", []))
        for t in tools or []
    }
    calls, i = [], start
    while i < len(ids):
        if ids[i] != tc_id:
            i += 1
            continue
        # A </tool_call> inside an argument tokenizes to the same id as the real one, so extend
        # the block to the first </tool_call> after which it is a complete <function> element.
        for end in (j for j in range(i + 1, len(ids)) if ids[j] == tc_end_id):
            raw = tokenizer.decode(ids[i + 1 : end], skip_special_tokens=False)
            if m := _CALL.fullmatch(raw):
                break
        else:
            raw = tokenizer.decode(ids[i + 1 :], skip_special_tokens=False)
            status = ToolCallParseStatus.UNCLOSED_BLOCK
            calls.append(ParsedToolCall(raw=raw, token_span=(i, len(ids)), status=status))
            break
        name, args = m[1], _arguments(m[2], index.get(m[1], {}))
        ok = required.get(name, set()) <= args.keys()
        calls.append(
            ParsedToolCall(
                raw=raw,
                name=name,
                arguments=args,
                token_span=(i, end + 1),
                status=ToolCallParseStatus.OK if ok else ToolCallParseStatus.MALFORMED_STRUCTURE,
            )
        )
        i = end + 1
    return calls


class SqlSafeNemotron3Config(Nemotron3RendererConfig):
    name: Literal["sql-safe-nemotron-3"] = "sql-safe-nemotron-3"


class SqlSafeNemotron3Renderer(Nemotron3Renderer):
    config_class = SqlSafeNemotron3Config

    def parse_response(self, token_ids, *, tools=None, prompt_ids=None):
        parsed = super().parse_response(token_ids, tools=tools, prompt_ids=prompt_ids)
        if not parsed.tool_calls:
            return parsed
        stops = set(self.get_stop_token_ids())
        ids = next((token_ids[:k] for k, t in enumerate(token_ids) if t in stops), token_ids)
        start = parsed.tool_calls[0].token_span[0]
        calls = parse_xml_tool_calls(
            self._tokenizer, ids, start, self._tool_call, self._tool_call_end, tools
        )
        return replace(parsed, tool_calls=calls)
