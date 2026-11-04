"""One agent's tool calls in an episode, run and rendered as the tool server does (simulator/tools.py).

Shared by every path that drives an episode outside verifiers: the training environment
(rl/env.py) and the teacher (sft/teacher.py). The same calls yield byte-identical observations
through any of them (tests/test_rl_env.py).
"""

import json
from dataclasses import dataclass, field
from typing import Any

from delta_world.simulator.base import Backend, EpisodeHandle
from delta_world.simulator.render import RenderConfig, render

SUBMITTED = "Submitted."


@dataclass
class AgentSession:
    backend: Backend
    handle: EpisodeHandle
    context: str  # the task, then each action and observation: for echo and repeat detection
    render_config: RenderConfig = field(default_factory=RenderConfig)
    observations: list[dict] = field(default_factory=list)  # text, role spans, type; for ECHO
    submitted: bool = False
    answer: str = ""

    def call(self, name: str, arguments: Any) -> tuple[str, dict | None]:
        """Runs one tool call. Returns its text and the observation it records: None for
        `submit` and for malformed calls, whose error text gets no CE."""
        if not isinstance(arguments, dict):
            arguments = _json(arguments)
        if arguments is None:
            return f"Error: the arguments of {name!r} are not a JSON object", None
        if name == "submit":
            self.submitted, self.answer = True, str(arguments.get("answer", ""))
            return SUBMITTED, None
        if name not in ("run_sql", "run_python"):
            return f"Error: unknown tool {name!r}", None
        key = "query" if name == "run_sql" else "code"
        action = arguments.get(key)
        if not isinstance(action, str):
            return f"Error: {name} needs a {key} argument", None
        result = (self.backend.run_sql if name == "run_sql" else self.backend.run_python)(self.handle, action)
        obs = render(result, self.render_config, action, self.context)
        self.context += f"\n{action}\n{obs.text}"
        recorded = {"text": obs.text, "spans": [[s.start, s.end, s.role] for s in obs.spans], "obs_type": obs.obs_type}
        self.observations.append(recorded)
        return obs.text, recorded


def _json(arguments: Any) -> dict | None:
    try:
        value = json.loads(arguments)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None
