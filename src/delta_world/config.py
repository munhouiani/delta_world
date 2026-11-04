"""config.yaml, the one place settings live.

Modal re-imports each app inside its container, and training runs in Python environments this
repository does not control, so neither the file nor a YAML parser can be assumed there. The
resolved config therefore travels as JSON in `DW_CONFIG_JSON`, which `modal_app/common.py` bakes
into every image and `scripts/run.py` sets for one run's overrides. Elsewhere it comes from the
file named by `DW_CONFIG`, or from config.yaml at the repository root.

Every setting is required and unknown ones are refused, so the file stays complete and a typo
fails at start-up. Nothing here has a default: values live only in the YAML.
"""

import json
import os
from dataclasses import asdict, dataclass, fields, is_dataclass
from functools import cache
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

ROOT = Path(__file__).resolve().parents[2]


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Model:
    base: str
    renderer: str
    tool_call_parser: str
    dtype: str
    max_sequence_tokens: int


@dataclass(frozen=True)
class Sampling:
    temperature: float
    top_p: float
    max_new_tokens: int
    turn_limit: int


@dataclass(frozen=True)
class Sandbox:
    memory_mb: int
    cpu_s: int
    open_files: int
    file_mb: int
    startup_s: float


@dataclass(frozen=True)
class Simulator:
    port: int
    root: str
    driver_memory: str
    render_max_tokens: int
    statement_timeout_s: float
    sandbox: Sandbox

    @property
    def url(self) -> str:
        return f"sc://localhost:{self.port}"


@dataclass(frozen=True)
class EpisodeService:
    app: str
    cpu: float
    simulators: int
    memory_base_mb: int
    memory_per_simulator_mb: int
    port: int
    step_budget_s: float
    max_concurrent_requests: int
    scaledown_s: int
    timeout_s: int
    startup_timeout_s: int
    health_timeout_s: int

    @property
    def memory_mb(self) -> int:
        return self.memory_base_mb + self.memory_per_simulator_mb * self.simulators


@dataclass(frozen=True)
class Teacher:
    model: str
    effort: str
    max_tokens: int
    workers: int
    episodes_per_family: dict[str, int]
    price_per_mtok_input: float
    price_per_mtok_output: float
    cpu: float
    memory_mb: int
    timeout_s: int


@dataclass(frozen=True)
class Sft:
    run: str
    dataset_dir: str
    traces_file: str
    per_family: int
    val_per_family: int
    dataset_seed: int
    nemo_config: str
    gpu: str
    gpus: int
    batch_size: int
    micro_batch_size: int
    learning_rate: float
    min_learning_rate: float
    warmup_init_learning_rate: float
    warmup_steps: int
    max_epochs: int
    max_steps: int
    val_period: int
    save_period: int
    timeout_s: int


@dataclass(frozen=True)
class Arm:
    ce_weight: float  # ECHO's λ; 0 is plain GRPO


@dataclass(frozen=True)
class Rl:
    nemo_config: str
    arms: dict[str, Arm]
    gpu: str
    gpus: int
    steps: int
    seed: int
    prompts_per_step: int
    rollouts_per_prompt: int
    micro_batch_size: int
    max_concurrent_sequences: int
    reference_kl_penalty: float
    token_level_loss: bool
    vllm_enforce_eager: bool
    vllm_prefix_caching: bool
    save_period: int
    checkpoint_deadline: str
    val_period: int
    val_samples: int
    concurrent_episode_steps: int
    timeout_s: int
    convert_gpu: str
    convert_timeout_s: int


@dataclass(frozen=True)
class Evaluation:
    splits: list[str]
    per_family: int
    samples: int
    concurrency: int
    output_dir: str
    cpu: float
    memory_mb: int
    timeout_s: int


@dataclass(frozen=True)
class Vllm:
    version: str
    app: str
    gpu: str
    port: int
    max_model_len: int
    ssm_cache_dtype: str
    max_concurrent_requests: int
    scaledown_s: int
    timeout_s: int
    startup_timeout_s: int
    health_timeout_s: int


@dataclass(frozen=True)
class ObservationCe:
    gpu: str
    output_dir: str
    timeout_s: int


@dataclass(frozen=True)
class Gguf:
    llama_cpp_commit: str
    file_stem: str
    cpu: float
    memory_mb: int
    timeout_s: int


@dataclass(frozen=True)
class HuggingFace:
    namespace: str | None
    private: bool
    hub_version: str
    dataset_repo: str
    dataset_license: str | None
    model_license: str
    model_license_name: str
    model_license_link: str
    models: dict[str, str]
    timeout_s: int


@dataclass(frozen=True)
class Volumes:
    runs: str
    hf_cache: str


@dataclass(frozen=True)
class Secrets:
    service: str
    wandb: str
    anthropic: str
    huggingface: str


@dataclass(frozen=True)
class Modal:
    python: str
    nemo_rl_image: str
    java_home: str
    download_dir: str
    volumes: Volumes
    secrets: Secrets


@dataclass(frozen=True)
class Tracking:
    enabled: bool
    entity: str | None
    project: str


@dataclass(frozen=True)
class Pins:
    python: str
    java: str
    spark: str
    delta: str


@dataclass(frozen=True)
class Config:
    model: Model
    sampling: Sampling
    simulator: Simulator
    episode_service: EpisodeService
    teacher: Teacher
    sft: Sft
    rl: Rl
    evaluation: Evaluation
    vllm: Vllm
    observation_ce: ObservationCe
    gguf: Gguf
    huggingface: HuggingFace
    modal: Modal
    tracking: Tracking
    pins: Pins


def _build(kind: Any, value: Any, path: str) -> Any:
    if is_dataclass(kind):
        if not isinstance(value, dict):
            raise ConfigError(f"{path} must be a mapping")
        names = {f.name for f in fields(kind)}
        if unknown := value.keys() - names:
            raise ConfigError(f"unknown settings in {path}: {sorted(unknown)}")
        if missing := names - value.keys():
            raise ConfigError(f"missing settings in {path}: {sorted(missing)}")
        hints = get_type_hints(kind)
        return kind(**{name: _build(hints[name], value[name], f"{path}.{name}") for name in names})
    origin = get_origin(kind)
    if origin is dict:
        item = get_args(kind)[1]
        return {key: _build(item, entry, f"{path}.{key}") for key, entry in value.items()}
    if origin is list:
        return [_build(get_args(kind)[0], entry, f"{path}[]") for entry in value]
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if kind in (str, int, float, bool) and not isinstance(value, kind):
        raise ConfigError(f"{path} must be a {kind.__name__}, not {value!r}")
    return value


def parse(raw: dict) -> Config:
    return _build(Config, raw, "config")


def read(path: Path | None = None) -> dict:
    """The settings as plain data, from the YAML file."""
    import yaml

    target = Path(path or os.environ.get("DW_CONFIG") or ROOT / "config.yaml")
    return yaml.safe_load(target.read_text())


def override(raw: dict, assignment: str) -> None:
    """Applies one `section.key=value` in place; the value is parsed as YAML."""
    import yaml

    key, separator, value = assignment.partition("=")
    if not separator:
        raise ConfigError(f"expected section.key=value, not {assignment!r}")
    *parents, leaf = key.split(".")
    node = raw
    for part in parents:
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"no setting {key!r}")
        node = node[part]
    if not isinstance(node, dict):
        raise ConfigError(f"no setting {key!r}")
    node[leaf] = yaml.safe_load(value)


@cache
def load() -> Config:
    """The settings of this process."""
    baked = os.environ.get("DW_CONFIG_JSON")
    return parse(json.loads(baked) if baked else read())


def as_json(config: Config | None = None) -> str:
    """The settings as the JSON that `DW_CONFIG_JSON` carries."""
    return json.dumps(asdict(config or load()), sort_keys=True)
