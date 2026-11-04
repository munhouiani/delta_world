"""The Backend protocol: what tools, generators and verifiers need from the simulator."""

from dataclasses import dataclass, field
from typing import Any, Protocol

from delta_world.simulator.names import Names


@dataclass
class EpisodeHandle:
    """An episode's session and namespace. Isolation is enforced here, not in the tools: the agent
    addresses `workspace.<names.schema>`, which lives in a schema unique to this episode."""

    episode_id: str
    names: Names
    session: Any


@dataclass
class ExecResult:
    ok: bool
    payload: str = ""  # plain rendering of the table, or stdout; simulator/render.py makes the observation
    error_class: str | None = None  # the error condition, e.g. NOT_SUPPORTED_WITH_SERVERLESS
    error_message: str | None = None
    raw_metrics: dict = field(default_factory=dict)  # operationMetrics etc, pre-normalization
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)  # plain Python values, physical names mapped back
    sqlstate: str | None = None
    truncated: bool = False  # more rows existed than were collected


class Backend(Protocol):
    def open_episode(self, episode_id: str, schema: str = "default", create: bool = True) -> EpisodeHandle:
        """A handle on the episode's namespace; `create=False` attaches to one another process
        created (the tool server, the verifier)."""
        ...

    def run_sql(self, h: EpisodeHandle, query: str) -> ExecResult: ...
    def run_python(self, h: EpisodeHandle, code: str) -> ExecResult: ...
    def list_volume(self, h: EpisodeHandle, path: str) -> ExecResult: ...

    def close_episode(self, h: EpisodeHandle, drop: bool = True) -> None:
        """Releases the handle; `drop=True` also drops the episode's namespace."""
        ...
