"""Delta-World behind NeMo RL's environment interface. The adapter translates calls; the Delta logic
stays in the simulator, generators, render path and verifiers.

NeMo RL v0.7.0's multi-turn rollout (`nemo_rl/experience/rollouts.py`) appends an environment's
observation as raw text, tokenized with no chat template. So each observation returned here is
the chat template's own bridge from the model's completion to its next generation prompt: the
tool-response turn and the assistant header, from the model's renderer
(`bridge_to_next_turn`). That is the token layout the model sees at inference, not a bare tool
result.

Per rollout:
- `datum` gives the prompt: the system prompt, the task and the tool schemas, rendered by the
  model's renderer into one pre-rendered user message (NeMo RL's datum shape).
- `step` parses the completion's tool calls with the renderer. It runs them through the backend
  and renders each result exactly as the tool server does (simulator/tools.py), so a seed yields the
  same observations through either path, then returns the bridge.
- The episode ends on `submit`, on a completion with no tool call, or at the turn limit. The
  verifier then runs in its own call, and its verdict is the reward.

For ECHO, every observation's keep-mask is computed here, over the same tokenization NeMo RL
applies to the returned text, and kept in the metadata (`keep_masks`, one per turn). It keeps
every token of a recorded tool body, as the authors' released code does (microsoft/echo-rl,
`world_loss_target: env_only`). The template scaffold stays out, and so does unrecorded output:
the harness's own errors (bad JSON, an unknown tool), the analogue of the released code's format
warnings. The metadata also accumulates `obs_tokens`, the episode's observation length |O|: all
tool-message content tokens, unrecorded ones included, as the released code's
`full_observation_body_count` includes warnings.

Open episodes live in this object, keyed by episode id; the metadata NeMo RL carries between
steps holds only plain values. `service.py` serves this class over HTTP, and `ray_env.py` is
the trainer's client for it.
"""

import threading
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from delta_world.config import load
from delta_world.rl.tokens import char_ranges
from delta_world.simulator.actions import AgentSession
from delta_world.simulator.base import Backend
from delta_world.simulator.render import RenderConfig
from delta_world.tasks import splits
from delta_world.tasks.taskset import SYSTEM_PROMPT


@dataclass
class _Episode:
    session: AgentSession  # the tool calls, run and rendered as the tool server does
    setup: dict
    prompt_ids: list[int]  # everything the model has seen, up to its next completion
    backend: Backend  # the simulator this episode lives on, for all of its steps


@dataclass
class StepResult:
    observation: str  # the bridge text NeMo RL appends
    observation_ids: list[int]  # the renderer's tokens for it; NeMo RL's re-tokenization must match
    metadata: dict
    reward: float
    terminated: bool


class DeltaWorldEnv:
    def __init__(self, backend: Backend | Sequence[Backend], renderer: Any, tokenizer: Any, tools: list[dict],
                 render_config: RenderConfig | None = None, max_turns: int | None = None):
        """`backend` may be several simulators: each new episode goes to the one with the fewest
        live episodes and stays there (its tables and session live in that simulator)."""
        self.backends = list(backend) if isinstance(backend, (list, tuple)) else [backend]
        self.backend = self.backends[0]
        self._load = Counter()  # live episodes per simulator, reserved before setup
        self._load_lock = threading.Lock()
        self.renderer, self.tokenizer, self.tools = renderer, tokenizer, tools
        self.render_config = render_config or RenderConfig()
        self.max_turns = max_turns or load().sampling.turn_limit
        self.episodes: dict[str, _Episode] = {}

    def datum(self, family: str, seed: int) -> tuple[str, list[int], dict]:
        """The rollout's prompt text and token ids, and its starting metadata."""
        instance = splits.instance(family, seed)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": instance.goal_prompt}]
        ids = self.renderer.render(messages, tools=self.tools, add_generation_prompt=True).token_ids
        metadata = {"family": family, "seed": seed, "instance_id": instance.instance_id,
                    "episode_id": None, "turns": 0, "keep_masks": [], "observations": [], "obs_tokens": 0}
        return self._decode(ids), list(ids), metadata

    def step(self, completion_ids: list[int], metadata: dict) -> StepResult:
        metadata = {**metadata, "turns": metadata["turns"] + 1}
        episode = self._episode(metadata)
        parsed = self.renderer.parse_response(completion_ids, tools=self.tools, prompt_ids=episode.prompt_ids)
        calls = list(parsed.tool_calls or [])
        if not calls:
            return self._finish(metadata, episode, "")
        results = [episode.session.call(call.name, call.arguments) for call in calls]  # (text, observation | None)
        if episode.session.submitted or metadata["turns"] >= self.max_turns:
            return self._finish(metadata, episode, "")
        messages = [{"role": "tool", "tool_call_id": getattr(c, "id", None) or f"call_{i}", "content": text}
                    for i, (c, (text, _)) in enumerate(zip(calls, results))]
        prior = episode.prompt_ids + list(completion_ids)
        bridge = self.renderer.bridge_to_next_turn(episode.prompt_ids, list(completion_ids), messages, tools=self.tools)
        if bridge is None or list(bridge.token_ids[: len(prior)]) != prior:
            raise RuntimeError("the renderer could not extend the conversation past this completion")
        text = self._decode(bridge.token_ids[len(prior):])
        episode.prompt_ids = list(bridge.token_ids)
        recorded = [obs for _, obs in results if obs is not None]
        metadata["keep_masks"] = [*metadata["keep_masks"], self.keep_mask(text, recorded)]
        metadata["obs_tokens"] = metadata.get("obs_tokens", 0) + self.body_tokens(text, [m["content"] for m in messages])
        metadata["observations"] = [*metadata["observations"], *recorded]
        return StepResult(text, list(bridge.token_ids[len(prior):]), metadata, 0.0, False)

    def keep_mask(self, observation: str, recorded: list[dict]) -> list[bool]:
        """Keep flags over NeMo RL's tokenization of `observation` (the bridge text): True on
        tokens wholly inside a recorded tool body. Everything else, scaffold included, is False."""
        ids = self.tokenizer(observation, add_special_tokens=False)["input_ids"]
        ranges = char_ranges(self.tokenizer, ids, observation)
        keep = [False] * len(ids)
        if ranges is None:
            return keep
        cursor = 0
        for obs in recorded:
            body = obs["text"]
            start = observation.find(body, cursor) if body else -1
            if start < 0:
                continue
            cursor = start + len(body)
            for t, (a, b) in enumerate(ranges):
                if start <= a < b <= cursor:
                    keep[t] = True
        return keep

    def body_tokens(self, observation: str, contents: list[str]) -> int:
        """This turn's share of |O|: tokens of `observation` wholly inside a tool message's
        content, recorded or not. The scaffold around the contents is not counted."""
        ids = self.tokenizer(observation, add_special_tokens=False)["input_ids"]
        ranges = char_ranges(self.tokenizer, ids, observation)
        if ranges is None:
            return 0
        bodies, cursor = [], 0
        for text in contents:
            start = observation.find(text, cursor) if text else -1
            if start < 0:
                continue
            cursor = start + len(text)
            bodies.append((start, cursor))
        return sum(any(s <= a < b <= e for s, e in bodies) for a, b in ranges)

    def close(self) -> None:
        while self.episodes:
            _, episode = self.episodes.popitem()
            self._release(episode.backend)
            episode.backend.close_episode(episode.session.handle)

    # -- internals ----------------------------------------------------------------------------

    def _episode(self, metadata: dict) -> _Episode:
        if metadata["episode_id"] is None:  # the first step: set the episode up
            instance = self._instance(metadata)
            episode_id = uuid.uuid4().hex[:12]
            backend = self._reserve()
            try:
                h = backend.open_episode(episode_id, instance.schema)
                setup = instance.setup(backend, h)
            except BaseException:
                self._release(backend)
                raise
            _, prompt_ids, _ = self.datum(metadata["family"], metadata["seed"])
            session = AgentSession(backend, h, instance.goal_prompt, self.render_config)
            self.episodes[episode_id] = _Episode(session, setup, prompt_ids, backend)
            metadata["episode_id"] = episode_id
        return self.episodes[metadata["episode_id"]]

    def _finish(self, metadata: dict, episode: _Episode, text: str) -> StepResult:
        instance = self._instance(metadata)
        try:
            verified = bool(instance.verifier(episode.backend, episode.session.handle,
                                             {**episode.setup, "answer": episode.session.answer}))
        finally:
            try:
                episode.backend.close_episode(episode.session.handle)
            finally:
                self.episodes.pop(metadata["episode_id"], None)
                self._release(episode.backend)
        return StepResult(text, [], {**metadata, "verified": verified}, float(verified), True)

    def _reserve(self) -> Backend:
        """The simulator with the fewest live episodes, counted before setup so that a burst
        of first steps spreads out."""
        with self._load_lock:
            backend = min(self.backends, key=lambda b: self._load[id(b)])
            self._load[id(backend)] += 1
            return backend

    def _release(self, backend: Backend) -> None:
        with self._load_lock:
            self._load[id(backend)] -= 1

    @staticmethod
    def _instance(metadata: dict):
        return splits.instance(metadata["family"], metadata["seed"])

    def _decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

