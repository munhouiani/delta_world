"""Observation rendering: normalization, identity scrubbing, truncation, span roles.

`render` turns an ExecResult into the observation text and a partition of that text into role
spans, in the plan's order:

1. deterministic row order: rows of a query without ORDER BY are sorted; commands keep the
   engine's order (DESCRIBE HISTORY newest first, as on Databricks);
2. runtime templating (<TS>, <MS>, <ID>), tagged env_unpredictable;
3. truncation to a head and tail within the token cap, around `... N rows omitted ...`, which
   carries a count and is env_unpredictable;
4. error normalization: condition and message, without the plan dump or stack;
5. identity templating (<USER>, <WS>, <ID>, <PATH>) and Catalyst expression IDs;
6. informativeness: headers, separators, nulls, mechanically derivable columns, words echoed
   from the producing action, and rows already seen in context are env_trivial.

Tokens here are words and symbols (`TOKEN`), a model-agnostic unit: the 800-token cap and the
role fractions are the same for every model. rl/tokens.py maps char spans onto real tokens.
"""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from delta_world.config import load
from delta_world.simulator.base import ExecResult
from delta_world.simulator.masks import ENV_PREDICTABLE, ENV_TRIVIAL, ENV_UNPREDICTABLE

TS, MS, ID, USER, WS, PATH = "<TS>", "<MS>", "<ID>", "<USER>", "<WS>", "<PATH>"

_USER_KEYS = {"userId", "userName"}
_PATH_KEYS = {"location"}
_EXPR_ID = re.compile(r"#\d+")  # Catalyst expression IDs, in plans and in MERGE predicates
_PLAN_ID = re.compile(r"plan_id=\d+")  # Spark's per-session plan node ids (Exchange, subqueries)
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_ISO_TS = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?")
_JAVA_TS = re.compile(  # java.util.Date.toString(), as in DESCRIBE TABLE EXTENDED
    r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) "
    r"\d{2} \d{2}:\d{2}:\d{2} \w+ \d{4}\b"
)
_STORAGE_URI = re.compile(r"\b(?:s3a?|abfss?|gs|wasbs?|file):/{1,3}[^\s'\"\],)]+")
_JAVA_OBJECT = re.compile(r"(?<=[A-Za-z])@[0-9a-f]{4,16}\b")  # Object.toString(): Proxy@6d9bc163

TOKEN = re.compile(r"\w+|[^\w\s]")
_TEMPLATE_TOKEN = re.compile(r"<(?:TS|MS|ID|USER|WS|PATH)>")
_ECHO_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")  # identifiers and keywords; not numbers
_REPEATED_ROW_MIN_TOKENS = 8  # shorter rows (a lone count) recur by coincidence

# Columns mechanically derivable from context, per observation type.
_DERIVABLE = {
    "history": {"version", "readVersion", "isolationLevel", "isBlindAppend", "engineInfo",
                "userMetadata", "job", "notebook", "clusterId", "queryHistoryStatementId"},
    "detail": {"format", "id", "name", "description", "location"},
}
_DERIVABLE_KEYS = {  # map keys whose values echo the agent's earlier statements
    "predicate", "matchedPredicates", "notMatchedPredicates", "notMatchedBySourcePredicates",
}


def template_text(text: str, identities: Mapping[str, str] = {}) -> str:
    """Templates runtime metadata and identity inside a string. `identities` maps exact strings
    known to identify the user or workspace (host, workspace id, user id) to their token."""
    for value, token in sorted(identities.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(value, token)
    text = _STORAGE_URI.sub(PATH, text)
    text = _EMAIL.sub(USER, text)
    text = _JAVA_OBJECT.sub(ID, text)
    text = _ISO_TS.sub(TS, text)
    text = _JAVA_TS.sub(TS, text)
    text = _UUID.sub(ID, text)
    text = _PLAN_ID.sub("plan_id=" + ID, text)
    return _EXPR_ID.sub("#" + ID, text)


def template_value(value: Any, identities: Mapping[str, str] = {}, key: str = "") -> Any:
    """Templates a structured result (rows as dicts, nested maps, lists) into JSON-ready values.
    Field names decide what text alone can't: durations, identity columns, storage paths."""
    if value is None or value == "":
        return value  # an empty field is information (e.g. a managed table's hidden location)
    if isinstance(value, (datetime, date)):
        return TS
    if key.endswith(("TimeMs", "DurationMs")):
        return MS
    if key.endswith(("_time", "Timestamp")) and isinstance(value, (int, str)):
        return TS
    if key in _USER_KEYS:
        return USER
    if key in _PATH_KEYS:
        return PATH
    if key.endswith("Id") and isinstance(value, (str, int)):
        return ID
    if isinstance(value, Mapping):
        return {k: template_value(v, identities, k) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [template_value(v, identities, key) for v in value]
    if isinstance(value, str):
        return template_text(value, identities)
    return value


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    role: str


@dataclass
class RenderedObs:
    text: str
    spans: list[Span]  # a partition of `text`
    obs_type: str
    truncated_tokens: int = 0

    def role_tokens(self) -> dict[str, int]:
        """Tokens per role; a token takes the role of the span it starts in."""
        counts = dict.fromkeys((ENV_PREDICTABLE, ENV_TRIVIAL, ENV_UNPREDICTABLE), 0)
        spans = iter(self.spans)
        span = next(spans, None)
        for m in TOKEN.finditer(self.text):
            while span is not None and m.start() >= span.end:
                span = next(spans, None)
            if span is not None:
                counts[span.role] += 1
        return counts

    def fraction(self, role: str) -> float:
        counts = self.role_tokens()
        return counts[role] / max(sum(counts.values()), 1)


def count_tokens(text: str) -> int:
    return len(TOKEN.findall(text))


@dataclass
class RenderConfig:
    max_tokens: int = field(default_factory=lambda: load().simulator.render_max_tokens)
    identities: Mapping[str, str] = field(default_factory=dict)
    count_tokens: Callable[[str], int] = count_tokens


def obs_type(action: str, result: ExecResult) -> str:
    """The observation type held-out CE is broken down by."""
    if not result.ok:
        return "error"
    statement = action.lstrip().upper()
    for prefix, kind in (
        ("DESCRIBE HISTORY", "history"), ("DESCRIBE DETAIL", "detail"), ("EXPLAIN", "plan"),
        ("MERGE", "dml_metrics"), ("INSERT", "dml_metrics"), ("UPDATE", "dml_metrics"),
        ("DELETE", "dml_metrics"), ("RESTORE", "dml_metrics"), ("OPTIMIZE", "dml_metrics"),
        ("SELECT", "query_result"), ("WITH", "query_result"), ("TABLE", "query_result"),
    ):
        if statement.startswith(prefix):
            return kind
    return "python_output" if not result.columns and result.payload and result.ok else "other"


class _Builder:
    """Accumulates text segments with roles; merges neighbours that share a role."""

    def __init__(self, echo_source: str):
        self.parts: list[tuple[str, str]] = []
        self.echo = {w.lower() for w in _ECHO_WORD.findall(echo_source)}

    def add(self, text: str, role: str) -> None:
        if not text:
            return
        if self.parts and self.parts[-1][1] == role:
            self.parts[-1] = (self.parts[-1][0] + text, role)
        else:
            self.parts.append((text, role))

    def tagged(self, text: str, role: str) -> None:
        """Adds text in `role`, with template tokens unpredictable and echoed words trivial."""
        pos = 0
        pieces = [(m.start(), m.end(), ENV_UNPREDICTABLE) for m in _TEMPLATE_TOKEN.finditer(text)]
        if role == ENV_PREDICTABLE:
            pieces += [
                (m.start(), m.end(), ENV_TRIVIAL)
                for m in _ECHO_WORD.finditer(text)
                if m.group().lower() in self.echo and not _inside(m.start(), pieces)
            ]
        for start, end, piece_role in sorted(pieces):
            self.add(text[pos:start], role)
            self.add(text[start:end], piece_role)
            pos = end
        self.add(text[pos:], role)

    def build(self) -> tuple[str, list[Span]]:
        spans, pos = [], 0
        for text, role in self.parts:
            spans.append(Span(pos, pos + len(text), role))
            pos += len(text)
        return "".join(t for t, _ in self.parts), spans


def _inside(pos: int, pieces: list[tuple[int, int, str]]) -> bool:
    return any(start <= pos < end for start, end, _ in pieces)


def _value(b: _Builder, value: Any, role: str, key: str = "") -> None:
    if value is None:
        b.add("null", ENV_TRIVIAL)
    elif isinstance(value, Mapping):
        b.add("{", ENV_TRIVIAL)
        for i, (k, v) in enumerate(sorted(value.items(), key=lambda kv: str(kv[0]))):
            b.add((", " if i else "") + f"{k}: ", ENV_TRIVIAL)
            _value(b, v, ENV_TRIVIAL if str(k) in _DERIVABLE_KEYS else role, str(k))
        b.add("}", ENV_TRIVIAL)
    elif isinstance(value, list):
        b.add("[", ENV_TRIVIAL)
        for i, v in enumerate(value):
            b.add(", " if i else "", ENV_TRIVIAL)
            _value(b, v, role, key)
        b.add("]", ENV_TRIVIAL)
    else:
        b.tagged(str(value), ENV_TRIVIAL if key in _DERIVABLE_KEYS else role)


def _lines_to_keep(costs: list[int], budget: int) -> tuple[int, int]:
    """How many head and tail lines fit in `budget`, alternating from both ends."""
    head = tail = used = 0
    while head + tail < len(costs):
        i = head if head <= tail else len(costs) - 1 - tail
        if used + costs[i] > budget:
            break
        used += costs[i]
        head, tail = (head + 1, tail) if head <= tail else (head, tail + 1)
    return head, tail


def render(result: ExecResult, cfg: RenderConfig, action: str = "", context: str = "") -> RenderedObs:
    """The observation for `result`. `action` is the statement or code that produced it and
    `context` the trajectory before it: words echoed from either are trivial, and so are rows
    already in `context`."""
    kind = obs_type(action, result)
    b = _Builder(context + "\n" + action)
    if not result.ok:
        message = (result.error_message or "").split("\n")[0].rstrip().rstrip(";")
        b.tagged(template_text(message, cfg.identities), ENV_PREDICTABLE)
        text, spans = b.build()
        return RenderedObs(text, spans, kind)
    single_text = (
        len(result.columns) == 1 and len(result.rows) == 1 and "\n" in str(result.rows[0][0])
    )  # EXPLAIN: one cell holding the whole plan
    if not result.columns or single_text:
        payload = str(result.rows[0][0]) if single_text else result.payload
        lines = template_text(payload, cfg.identities).splitlines() or [""]
        rows_as_lines = [[(line, ENV_PREDICTABLE)] for line in lines]
        header: list[tuple[str, str]] = []
        unit = "lines"
    else:
        rows = [dict(zip(result.columns, row)) for row in result.rows]
        rows = [template_value(row, cfg.identities) for row in rows]
        if kind == "query_result" and not re.search(r"\bORDER\s+BY\b", action, re.IGNORECASE):
            rows.sort(key=lambda row: repr(list(row.values())))
        derivable = _DERIVABLE.get(kind, set())
        header = [(" | ".join(result.columns), ENV_TRIVIAL)]
        rows_as_lines = [
            [(col, ENV_TRIVIAL if col in derivable else ENV_PREDICTABLE, row[col]) for col in result.columns]
            for row in rows
        ]
        unit = "rows"

    def emit(line: list, builder: _Builder) -> None:
        for i, cell in enumerate(line):
            if i:
                builder.add(" | ", ENV_TRIVIAL)
            if len(cell) == 2:  # a text line
                builder.tagged(cell[0], cell[1])
            else:
                _value(builder, cell[2], cell[1], cell[0])

    def line_text(line: list) -> str:
        scratch = _Builder("")
        emit(line, scratch)
        return scratch.build()[0]

    texts = [line_text(line) for line in rows_as_lines]
    budget = cfg.max_tokens - sum(cfg.count_tokens(h) for h, _ in header) - 8
    costs = [cfg.count_tokens(t) + 1 for t in texts]
    head, tail = _lines_to_keep(costs, budget) if sum(costs) > budget else (len(texts), 0)
    omitted = len(texts) - head - tail
    truncated_tokens = sum(costs[head:len(costs) - tail]) if omitted else 0

    for h, role in header:
        b.add(h + "\n", role)
    keep = list(range(head)) + ([None] if omitted or result.truncated else []) + list(range(len(texts) - tail, len(texts)))
    for n, i in enumerate(keep):
        if n:
            b.add("\n", ENV_TRIVIAL)
        if i is None:
            more = f"at least {omitted}" if result.truncated else str(omitted)
            b.add(f"... {more} {unit} omitted ...", ENV_UNPREDICTABLE)
        elif cfg.count_tokens(texts[i]) >= _REPEATED_ROW_MIN_TOKENS and texts[i] in context:
            b.add(texts[i], ENV_TRIVIAL)  # novelty 0: this row is already in the trajectory
        else:
            emit(rows_as_lines[i], b)
    text, spans = b.build()
    return RenderedObs(text, spans, kind, truncated_tokens)
