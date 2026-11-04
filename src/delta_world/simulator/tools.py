"""The agent's tools, served to every rollout of a worker by one MCP server.

verifiers launches this server as `python -m delta_world.simulator.tools`, so keep the `__main__` block.
Each call attaches to the episode named in the rollout state (set up by tasks/taskset.py) and
keeps that episode's session across calls, so session state such as temp views persists.
Results come back rendered (simulator/render.py); each observation's role spans are recorded in the
rollout state, for held-out scoring.
"""

import asyncio
from collections import OrderedDict
from dataclasses import dataclass

import verifiers.v1 as vf
from pydantic import Field

from delta_world.config import load
from delta_world.simulator import connect
from delta_world.simulator.actions import SUBMITTED
from delta_world.simulator.base import Backend, EpisodeHandle, ExecResult
from delta_world.simulator.render import RenderConfig, render


class DeltaWorldState(vf.State):
    episode_id: str = ""
    schema_name: str = ""
    prompt: str = ""
    submitted: bool = False
    answer: str = ""  # family E's answer, given to submit
    observations: list[dict] = Field(default_factory=list)  # rendered text, role spans, obs type


class DeltaWorldToolsetConfig(vf.SharedToolsetConfig):
    spark_url: str = Field(default_factory=lambda: load().simulator.url)
    max_episodes: int = 256
    """Episode sessions kept open; the least recently used is released beyond this."""


@dataclass
class _Episode:
    handle: EpisodeHandle
    context: str  # the prompt, then each action and observation: for echo and repeat detection


class DeltaWorldToolset(vf.Toolset[DeltaWorldToolsetConfig, DeltaWorldState]):
    TOOL_PREFIX = None  # tools are advertised bare (`run_sql`); the names are action tokens

    async def setup(self) -> None:
        self.backend: Backend = connect(self.config.spark_url)
        self.render_config = RenderConfig()
        self.episodes: OrderedDict[str, _Episode] = OrderedDict()
        self._exit_stack.callback(self.close)  # runs when the server shuts down

    def close(self) -> None:
        """Releases every episode session. Left open, their cleanup at interpreter exit retries
        against a simulator that may already be gone, for minutes."""
        while self.episodes:
            _, episode = self.episodes.popitem()
            self.backend.close_episode(episode.handle, drop=False)

    def _episode(self) -> _Episode:
        episode_id = self.state.episode_id
        if not episode_id:
            raise vf.ToolsetError("no episode is set up for this rollout")
        episode = self.episodes.get(episode_id)
        if episode is None:
            handle = self.backend.open_episode(episode_id, self.state.schema_name, create=False)
            episode = self.episodes[episode_id] = _Episode(handle, self.state.prompt)
            while len(self.episodes) > self.config.max_episodes:
                _, old = self.episodes.popitem(last=False)
                self.backend.close_episode(old.handle, drop=False)
        self.episodes.move_to_end(episode_id)
        return episode

    def _observe(self, episode: _Episode, action: str, result: ExecResult) -> str:
        obs = render(result, self.render_config, action, episode.context)
        episode.context += f"\n{action}\n{obs.text}"
        self.state.observations.append({
            "text": obs.text,
            "spans": [[s.start, s.end, s.role] for s in obs.spans],
            "obs_type": obs.obs_type,
        })
        return obs.text

    @vf.tool
    async def run_sql(self, query: str) -> str:
        """Run one SQL statement and return its result table or error."""
        episode = self._episode()
        result = await asyncio.to_thread(self.backend.run_sql, episode.handle, query)
        return self._observe(episode, query, result)

    @vf.tool
    async def run_python(self, code: str) -> str:
        """Run Python with a Spark Connect session bound to `spark`, and return what it printed."""
        episode = self._episode()
        result = await asyncio.to_thread(self.backend.run_python, episode.handle, code)
        return self._observe(episode, code, result)

    @vf.tool
    async def submit(self, answer: str = "") -> str:
        """Declare the task done. Call it once, after checking your work. If the task asks a
        question, pass the answer as a single value."""
        self.state.submitted = True
        self.state.answer = answer
        return SUBMITTED


def tool_specs() -> list[dict]:
    """The tool schemas verifiers advertises (MCP's view of the toolset), in OpenAI wire form:
    what the model's chat template renders, for the v1 taskset and the NeMo RL adapter alike."""
    from mcp.server.mcpserver import MCPServer

    mcp = MCPServer("delta-world")
    DeltaWorldToolset(vf.ToolsetConfig()).register(mcp)
    return [
        {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}}
        for t in asyncio.run(mcp.list_tools())
    ]


if __name__ == "__main__":
    DeltaWorldToolset.run()
