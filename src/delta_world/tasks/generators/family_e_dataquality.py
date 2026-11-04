"""Family E, data-quality investigation of an unseen schema.

The agent answers one question about a table it has not been shown and passes the answer to
`submit(answer=...)`. The table is dirty in the ways real ones are:
- category values in inconsistent case and with stray spaces ('north', 'North', ' NORTH ');
- repeated rows;
- NULLs;
- out-of-range numbers;
- distractor columns.

Every question can only be answered correctly by noticing the dirt. The tables are too large
(150-300 rows) to read whole, so the agent must aggregate. Gold answers come from the
generator's own data, with the semantics the question states. The verifier compares numbers
within 1e-6 and strings exactly, ignoring case and quotes. Lists, ranges and prose are wrong.

This is the most retrieval-like family: its observations are data, not dynamics.
"""

import random
from dataclasses import dataclass
from decimal import Decimal

from delta_world.simulator.base import Backend, EpisodeHandle
from delta_world.tasks.generators.base import SetupState, TaskInstance, values_clause

GENERATOR_VERSION = "E-v4"
SCHEMAS = ["warehouse", "stores", "fleet", "clinic", "school", "library"]
TABLES = ["inventory", "visits", "trips", "loans", "orders", "shifts"]
CATEGORIES = {
    "region": ["north", "south", "east", "west"],
    "status": ["open", "closed", "pending"],
    "channel": ["web", "store", "phone"],
    "grade": ["gold", "silver", "bronze", "basic"],
}
NUMBERS = {"amount": "DECIMAL(10,2)", "quantity": "INT", "score": "INT", "weight": "DECIMAL(10,2)"}
QUESTIONS = ("distinct_clean", "duplicates", "dedup_total")
LIMITS = {"amount": 1000, "quantity": 500, "score": 100, "weight": 1000}  # the valid range is [0, limit]


def clean(value: str | None) -> str | None:
    """A category value with case and surrounding spaces ignored (SQL: lower(trim(v)))."""
    return None if value is None else value.strip(" ").lower()


@dataclass(frozen=True)
class FamilyE:
    family: str = "E"
    n_rows: tuple[int, int] = (150, 300)
    n_distractors: tuple[int, int] = (1, 3)
    null_rate: float = 0.1
    dirty_rate: tuple[float, float] = (0.15, 0.3)
    duplicate_rate: tuple[float, float] = (0.03, 0.08)
    out_of_range_rate: float = 0.05

    def generate(self, seed: int) -> TaskInstance:
        rng = random.Random(f"{self.family}:{seed}")
        schema, table_name = rng.choice(SCHEMAS), rng.choice(TABLES)
        table = f"workspace.{schema}.{table_name}"
        category, number = rng.choice(sorted(CATEGORIES)), rng.choice(sorted(NUMBERS))
        distractors = rng.sample([c for c in CATEGORIES if c != category], rng.randint(*self.n_distractors))
        columns = ["id", category, number, *distractors]
        question = rng.choice(QUESTIONS)
        n = rng.randint(*self.n_rows)
        dirty, duplicates = rng.uniform(*self.dirty_rate), rng.uniform(*self.duplicate_rate)
        difficulty = {"n_tables": 1, "n_rows": n, "n_columns": len(columns), "question": question,
                      "dirty_rate": round(dirty, 2), "duplicate_rate": round(duplicates, 2)}
        limit = LIMITS[number]

        def maybe_null(value):
            return None if rng.random() < self.null_rate else value

        def soil(value: str) -> str:
            if rng.random() >= dirty:
                return value
            shape = rng.choice([str.upper, str.title, str.lower])
            return rng.choice(["", " ", "  "]) + shape(value) + rng.choice(["", " "])

        def number_value():
            if rng.random() < self.out_of_range_rate:
                bad = rng.choice([-rng.randint(1, limit), limit + rng.randint(1, limit)])
            else:
                bad = rng.randint(0, limit)
            return bad if NUMBERS[number] == "INT" else Decimal(bad * 100 + rng.randint(0, 99)) / 100

        values = CATEGORIES[category]
        weights = [len(values) - i for i in range(len(values))]  # a clear most common value
        rows: list[tuple] = []
        for i in range(1, n + 1):
            if rows and rng.random() < duplicates:
                rows.append((i, *rng.choice(rows)[1:]))  # repeats an earlier row except its id
                continue
            cat = maybe_null(soil(rng.choices(values, weights)[0]))
            rows.append((i, cat, maybe_null(number_value()),
                         *(maybe_null(soil(rng.choice(CATEGORIES[d]))) for d in distractors)))

        cats = [clean(r[1]) for r in rows]
        if question == "distinct_clean":
            text = (f"How many distinct values does `{category}` have once letter case and surrounding "
                    "spaces are ignored? Do not count NULL.")
            answer = len({c for c in cats if c is not None})
        elif question == "duplicates":
            text = ("How many rows repeat an earlier row exactly in every column except `id`? "
                    "Treat NULLs as equal to each other.")
            answer = len(rows) - len({r[1:] for r in rows})
        else:  # dedup_total
            text = (f"Some rows repeat an earlier row exactly in every column except `id`. Drop those repeats "
                    "(treating NULLs as equal to each other), then give the total of "
                    f"`{number}` over the remaining rows. Ignore NULLs.")
            answer = sum((u[1] for u in {r[1:] for r in rows} if u[1] is not None), Decimal(0))

        types = {"id": "INT", category: "STRING", number: NUMBERS[number], **{d: "STRING" for d in distractors}}
        defs = ", ".join(f"{c} {types[c]}" for c in columns)
        statements = [f"CREATE TABLE {table} ({defs}) USING DELTA",
                      f"INSERT INTO {table} VALUES {values_clause(rows)}"]

        def setup(backend: Backend, h: EpisodeHandle) -> SetupState:
            for sql in statements:
                result = backend.run_sql(h, sql)
                if not result.ok:
                    raise RuntimeError(f"setup statement failed: {sql}\n{result.error_message}")
            return {"table": table, "gold": str(answer)}

        prompt = (f"Answer a question about the table `{table}`. {text} Investigate the table with "
                  "queries, then call submit with the answer as a single value.")
        return TaskInstance(
            instance_id=f"{self.family}-s{seed}",
            family=self.family,
            seed=seed,
            difficulty=difficulty,
            schema=schema,
            setup=setup,
            goal_prompt=prompt,
            verifier=answer_matches,
            expected_turns=5,
            setup_sql=statements,
            generator_version=GENERATOR_VERSION,
        )


def answer_matches(backend: Backend, h: EpisodeHandle, state: dict) -> bool:
    """The submitted answer equals the gold one: within 1e-6 for numbers, exactly otherwise."""
    given = str(state.get("answer") or "").strip().strip("'\"`").strip()
    gold = state["gold"]
    try:
        return abs(Decimal(given) - Decimal(gold)) <= Decimal("1e-6")
    except ArithmeticError:
        return given.lower() == gold.lower() and given != ""
