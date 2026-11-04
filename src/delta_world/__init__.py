"""Delta-World: world modeling for data-engineering agents.

The verifiers loader resolves `env.taskset.id = "delta-world"` by importing this package and taking
the single Taskset subclass exported in `__all__`. The export is lazy, so environments without
verifiers (the NeMo RL container) can import the package's other modules.
"""

__all__ = ["DeltaWorldTaskset"]


def __getattr__(name: str):
    if name == "DeltaWorldTaskset":
        from delta_world.tasks.taskset import DeltaWorldTaskset

        return DeltaWorldTaskset
    raise AttributeError(f"module 'delta_world' has no attribute {name!r}")
