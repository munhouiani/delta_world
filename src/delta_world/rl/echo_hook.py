"""Installs ECHO's worker patch in NeMo RL's policy workers, at their start-up.

The Megatron policy workers are Ray actors in their own venv. NeMo RL's `init_ray` passes the
driver's environment through to them, so the training image puts
`import delta_world.rl.echo_hook` in a `.pth` file in that venv. When `DW_ECHO=1`, the
hook waits for `megatron_policy_worker` to be imported and then wraps its
`process_global_batch` (`echo.install_worker_patches`). Otherwise it does nothing, so the GRPO
arm runs NeMo RL unchanged.
"""

import importlib.abc
import importlib.util
import os
import sys

TARGET = "nemo_rl.models.policy.workers.megatron_policy_worker"


class _PatchOnImport(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        sys.meta_path.remove(self)  # find the real spec, once
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        original_exec = loader.exec_module

        def exec_module(module):
            original_exec(module)
            from delta_world.rl.echo import install_worker_patches

            install_worker_patches()

        loader.exec_module = exec_module
        return spec


if os.environ.get("DW_ECHO") == "1" and not any(isinstance(f, _PatchOnImport) for f in sys.meta_path):
    sys.meta_path.insert(0, _PatchOnImport())
