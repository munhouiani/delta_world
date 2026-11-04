"""The Verifier contract.

Binary, run against the final state after the episode, in a separate process, never exposed to
the agent. Verifiers go through the Backend contract.
`state` is what the instance's setup observed on that backend (generators/base.SetupState).
"""

from typing import Any, Protocol

from delta_world.simulator.base import Backend, EpisodeHandle


class Verifier(Protocol):
    def __call__(self, backend: Backend, h: EpisodeHandle, state: dict[str, Any]) -> bool: ...
