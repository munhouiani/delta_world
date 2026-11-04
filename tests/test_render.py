import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from delta_world.simulator.base import ExecResult
from delta_world.simulator.masks import ENV_PREDICTABLE, ENV_TRIVIAL, ENV_UNPREDICTABLE
from delta_world.simulator.render import RenderConfig, render, template_text, template_value


def test_template_text_runtime_metadata():
    assert template_text('["(id#391 = id#393)"]') == '["(id#<ID> = id#<ID>)"]'
    assert template_text("Exchange SinglePartition, [plan_id=4697]") == "Exchange SinglePartition, [plan_id=<ID>]"
    assert template_text("at 2026-10-29 18:15:00.079 UTC") == "at <TS> UTC"
    assert template_text("Created Wed Oct 29 18:15:00 UTC 2026") == "Created <TS>"
    assert template_text("UnityCatalogV2Proxy@6d9bc163, t") == "UnityCatalogV2Proxy<ID>, t"
    assert template_text("id 0f8fad5b-d9cb-469f-a165-70867728950e") == "id <ID>"


def test_template_text_identity_and_paths():
    identities = {"dbc-12345678-abcd.cloud.databricks.com": "<WS>", "1234567890": "<WS>"}
    text = "owner a.b+c@example.com on dbc-12345678-abcd.cloud.databricks.com ws 1234567890"
    assert template_text(text, identities) == "owner <USER> on <WS> ws <WS>"
    assert template_text("Location: s3://bucket/uc/tables/x, next") == "Location: <PATH>, next"


def test_template_value_uses_field_names():
    row = {
        "version": 3,
        "timestamp": datetime(2026, 10, 29),
        "userName": "someone@example.com",
        "clusterId": "0123-456789-abc",
        "location": "",
        "operationMetrics": {"executionTimeMs": "5749", "numOutputRows": "2"},
    }
    assert template_value(row) == {
        "version": 3,
        "timestamp": "<TS>",
        "userName": "<USER>",
        "clusterId": "<ID>",
        "location": "",
        "operationMetrics": {"executionTimeMs": "<MS>", "numOutputRows": "2"},
    }


REPO = Path(__file__).parents[1]
EXPECTED = REPO / "tests/golden/render"


def golden_history() -> tuple[ExecResult, str]:
    steps = json.loads((REPO / "tests/fidelity/golden/a_time_travel.json").read_text())["steps"]
    context = "\n".join(s["sql"] for s in steps[:13] if "sql" in s)
    h = next(s for s in steps if s["step"] == "history_final")
    rows = [tuple(r[c] for c in h["columns"]) for r in h["rows"]]
    return ExecResult(ok=True, columns=h["columns"], rows=rows), context


def cases() -> dict:
    history, context = golden_history()
    return {
        "sort": (ExecResult(ok=True, columns=["id", "v"], rows=[(3, "c"), (1, "a"), (2, "b")]),
                 "SELECT id, v FROM workspace.retail.t", ""),
        "keep_order_by": (ExecResult(ok=True, columns=["id"], rows=[(3,), (1,), (2,)]),
                          "SELECT id FROM workspace.retail.t ORDER BY v DESC", ""),
        "template": (ExecResult(ok=True, columns=["version", "timestamp", "operationMetrics"], rows=[
                         (1, datetime(2026, 10, 29, 18, 15), {"executionTimeMs": "5749", "numOutputRows": "2"})]),
                     "DESCRIBE HISTORY workspace.retail.t", ""),
        "truncate": (ExecResult(ok=True, columns=["id", "name"], rows=[(i, f"name{i}") for i in range(400)]),
                     "SELECT id, name FROM workspace.retail.big", ""),
        "error": (ExecResult(ok=False, error_class="NOT_SUPPORTED_WITH_SERVERLESS", error_message=(
                      "[NOT_SUPPORTED_WITH_SERVERLESS] CACHE TABLE is not supported on serverless compute. "
                      "SQLSTATE: 0A000;\nCacheTable [workspace, retail, r], false, false\n+- Relation r[id#4182]")),
                  "CACHE TABLE workspace.retail.r", ""),
        "identity": (ExecResult(ok=True, columns=["col_name", "data_type"], rows=[
                         ("Owner", "someone@example.com"), ("Location", "s3://bucket/uc/tables/x"),
                         ("Workspace", "dbc-12345678-abcd")]),
                     "DESCRIBE TABLE EXTENDED workspace.retail.t", ""),
        "informativeness": (history, "DESCRIBE HISTORY workspace.delta_world_capture.orders", context),
    }


def as_json(obs) -> dict:
    return {"text": obs.text, "spans": [[s.start, s.end, s.role] for s in obs.spans],
            "obs_type": obs.obs_type, "truncated_tokens": obs.truncated_tokens}


@pytest.mark.parametrize("name", list(cases()))
def test_render_matches_golden(name):
    result, action, context = cases()[name]
    cfg = RenderConfig(identities={"dbc-12345678-abcd": "<WS>"})
    got = as_json(render(result, cfg, action, context))
    path = EXPECTED / f"{name}.json"
    if os.environ.get("UPDATE_GOLDEN"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(got, indent=1) + "\n")
    assert got == json.loads(path.read_text())


def test_render_transforms():
    obs = {name: render(r, RenderConfig(identities={"dbc-12345678-abcd": "<WS>"}), a, c)
           for name, (r, a, c) in cases().items()}
    assert obs["sort"].text.splitlines()[1:] == ["1 | a", "2 | b", "3 | c"]
    assert obs["keep_order_by"].text.splitlines()[1:] == ["3", "1", "2"]
    assert "<TS>" in obs["template"].text and "<MS>" in obs["template"].text
    assert "... " in obs["truncate"].text and obs["truncate"].truncated_tokens > 0
    assert obs["error"].text == (
        "[NOT_SUPPORTED_WITH_SERVERLESS] CACHE TABLE is not supported on serverless compute. SQLSTATE: 0A000")
    assert "@" not in obs["identity"].text and "<USER>" in obs["identity"].text and "<WS>" in obs["identity"].text
    for o in obs.values():
        assert [s.start for s in o.spans[1:]] == [s.end for s in o.spans[:-1]]  # a partition
        assert o.spans[0].start == 0 and o.spans[-1].end == len(o.text)
        for s in o.spans:
            if "<TS>" in o.text[s.start:s.end] or "omitted" in o.text[s.start:s.end]:
                assert s.role == ENV_UNPREDICTABLE


def test_history_is_mostly_not_predictable():
    result, context = golden_history()
    obs = render(result, RenderConfig(), "DESCRIBE HISTORY workspace.delta_world_capture.orders", context)
    assert obs.fraction(ENV_PREDICTABLE) < 0.5
    assert obs.fraction(ENV_TRIVIAL) > obs.fraction(ENV_PREDICTABLE)
