"""The tests that need NeMo RL's own image: the ECHO loss against the authors' formula, the worker
patch in the Megatron venv, and the start-up hook.

    modal run -m modal_app.container_tests
"""

import subprocess

import modal

from modal_app.common import NEMO_RL, ROOT, SOURCE, WORKER_VENV, nemo_image

TESTS = "/work/tests/container"
app = modal.App("delta-world-container-tests",
                image=nemo_image().add_local_dir(ROOT / "tests" / "container", TESTS, copy=True, ignore=["**/__pycache__"]))


@app.function(cpu=4, timeout=1800)
def test(args: str = "-q") -> int:
    worker = f"PYTHONPATH={SOURCE}:{NEMO_RL} {WORKER_VENV}/bin/python"
    patched = "from nemo_rl.models.policy.workers import megatron_policy_worker as w; "
    script = (
        f"cd {NEMO_RL} && (python -c 'import pytest' 2>/dev/null || uv pip install -q pytest) && "
        f"PYTHONPATH={SOURCE} python -m pytest {args} -p no:cacheprovider {TESTS}"
        # The worker patch, in the Megatron worker's own venv, where the policy workers run.
        f" && {worker} -c 'import delta_world.rl.echo as e; e.install_worker_patches(); e.install_worker_patches(); "
        f"{patched}assert w.process_global_batch._echo; print(\"worker patch installs\")'"
        # The start-up hook patches on import, and only with DW_ECHO=1.
        f" && DW_ECHO=1 {worker} -c 'import delta_world.rl.echo_hook; "
        f"{patched}assert getattr(w.process_global_batch, \"_echo\", False); print(\"hook patches with DW_ECHO=1\")'"
        f" && {worker} -c 'import delta_world.rl.echo_hook; "
        f"{patched}assert not getattr(w.process_global_batch, \"_echo\", False); print(\"hook idle without DW_ECHO\")'"
        # The training driver imports in NeMo RL's environment.
        f" && PYTHONPATH={SOURCE} python -c 'import delta_world.rl.train_grpo; print(\"train_grpo imports\")'"
    )
    return subprocess.run(["bash", "-lc", script], check=False).returncode


@app.local_entrypoint()
def main(args: str = "-q") -> None:
    if code := test.remote(args):
        raise SystemExit(code)
