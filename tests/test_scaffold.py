import importlib
import pkgutil

import pytest
from verifiers.v1.utils.loaders import taskset_class

import delta_world
from delta_world.simulator.versions import check

# What only NeMo RL's image has.
OPTIONAL = {"torch", "nemo_rl", "ray"}


def test_every_module_imports():
    for mod in pkgutil.walk_packages(delta_world.__path__, prefix="delta_world."):
        try:
            importlib.import_module(mod.name)
        except ModuleNotFoundError as e:
            if e.name.split(".")[0] not in OPTIONAL:
                raise


def test_verifiers_resolves_taskset_id():
    # `vf-eval delta-world` goes through this loader.
    assert taskset_class("delta-world") is delta_world.DeltaWorldTaskset


def test_version_pins():
    check({"java": "17.0.21.0.2", "spark": "4.2.0 abc123", "python": "3.12.12"})
    with pytest.raises(RuntimeError, match="java pinned 17, found 27"):
        check({"java": "27.0.1"})
    with pytest.raises(RuntimeError, match="spark"):
        check({"spark": "4.2.1"})
