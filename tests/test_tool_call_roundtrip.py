"""Every SQL string survives rendering and parsing with the SQL-safe renderer (rl/renderer.py)."""

import functools
import json

import pytest

renderers = pytest.importorskip("renderers")
pytest.importorskip("transformers")


from delta_world.config import load
from delta_world.simulator.tools import tool_specs

MERGE = r"""MERGE INTO main.sales.orders AS t
USING (
  SELECT id, "Note Text" AS note, amount
  FROM main.staging.updates
  WHERE amount > 0 AND amount < 1000 AND region <> 'EU&UK'
) AS s
ON t.id = s.id
WHEN MATCHED AND s.note LIKE 'a\_b%' ESCAPE '\\' THEN
  UPDATE SET t.note = concat(s.note, '\n', 'it''s done'), t.amount = s.amount
WHEN NOT MATCHED THEN
  INSERT (id, note, amount) VALUES (s.id, s.note, s.amount)
-- upsert staged rows"""

CASES = {
    "lt": "SELECT * FROM t WHERE a < 5",
    "gt": "SELECT * FROM t WHERE a > 5",
    "amp": "SELECT 6 & 3 AS bits, 'R&D' AS dept",
    "entities": "SELECT '&lt;&gt;&amp;&quot;' AS e WHERE a <> b AND c <= d",
    "single_quote": "SELECT 'x' AS s",
    "sql_escaped_quote": "SELECT 'it''s' AS s",
    "double_quote": 'SELECT "col name" FROM "my table" WHERE x = "y"',
    "newlines": "SELECT a,\n  b\nFROM t\n\nWHERE c = 1",
    "tab_crlf": "SELECT\ta\r\nFROM t",
    "backslashes": r"SELECT '\\' AS a, '\\\\' AS b, 'C:\temp\new' AS c",
    "literal_backslash_n": r"SELECT 'line1\nline2' AS s",
    "like_escape": r"SELECT * FROM t WHERE c LIKE 'a\_b' ESCAPE '\\'",
    "trailing_comment": "SELECT 1 -- trailing comment",
    "merge": MERGE,
    "close_parameter": "SELECT '</parameter>' AS x",
    "close_function": "SELECT '</function>' AS x",
    "close_tool_call": "SELECT '</tool_call>' AS x",
    "open_tool_call": "SELECT '<tool_call>' AS x",
    "json_lookalike": 'SELECT \'{"name": "run_sql", "arguments": {"query": "DROP"}}\' AS j',
    "empty": "",
    "surrounding_spaces": "  SELECT 1  ",
    "surrounding_newlines": "\nSELECT 1\n",
    "tokenizer_cleanup": "SELECT a , b FROM t WHERE status = 'shipped'",
}


@functools.cache
def _tools():
    return tool_specs()


@functools.cache
def _tokenizer(model):
    try:
        return renderers.base.load_tokenizer(model)
    except OSError as e:
        pytest.skip(f"tokenizer unavailable: {e}")


def _roundtrip(tok, renderer, sql):
    tools = _tools()
    messages = [
        {"role": "system", "content": "You are a Databricks agent."},
        {"role": "user", "content": "Run the query."},
    ]
    call = {
        "id": "call_0",
        "type": "function",
        "function": {"name": "run_sql", "arguments": {"query": sql}},
    }
    history = [*messages, {"role": "assistant", "content": "", "tool_calls": [call]}]

    prompt = renderer.render_ids(messages, tools=tools, add_generation_prompt=True)
    ids = renderer.render_ids(history, tools=tools)
    assert ids == tok.apply_chat_template(
        history, tools=tools, enable_thinking=False, return_dict=False
    )
    assert ids[: len(prompt)] == prompt
    completion = ids[len(prompt) :]
    stops = renderer.get_stop_token_ids()
    completion = completion[: next(i for i, t in enumerate(completion) if t in stops) + 1]

    (parsed,) = renderer.parse_response(completion, tools=tools, prompt_ids=prompt).tool_calls
    assert (parsed.status, parsed.name) == (renderers.ToolCallParseStatus.OK, "run_sql")
    args = json.loads(parsed.arguments) if isinstance(parsed.arguments, str) else parsed.arguments
    assert args == {"query": sql}


@pytest.mark.parametrize("sql", CASES.values(), ids=CASES)
def test_run_sql_roundtrip(sql):
    model = load().model
    tok = _tokenizer(model.base)
    config = renderers.configs.CustomRendererConfig(import_path=model.renderer, enable_thinking=False)
    _roundtrip(tok, renderers.create_renderer(tok, config), sql)
