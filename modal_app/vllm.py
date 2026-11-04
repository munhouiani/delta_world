"""A model behind an OpenAI-compatible vLLM server, for evaluation. Token-guarded.

scripts/run.py deploys one per model, naming it with `DW_VLLM_APP`, `DW_VLLM_MODEL` (a Hub id, or a
path under /runs) and `DW_VLLM_NAME`, and stops it afterwards. The container re-imports this file
without that deploy-time environment, so the image carries the model and its served name.
"""

import os
import subprocess

import modal

from modal_app.common import config, secret, vllm_image, volumes

settings = config.vllm
MODEL = os.environ.get("DW_VLLM_MODEL", config.model.base)
NAME = os.environ.get("DW_VLLM_NAME", "model")
app = modal.App(os.environ.get("DW_VLLM_APP", settings.app), image=vllm_image(DW_VLLM_MODEL=MODEL, DW_VLLM_NAME=NAME))


@app.function(gpu=settings.gpu, timeout=settings.timeout_s, scaledown_window=settings.scaledown_s, max_containers=1,
              volumes=volumes, secrets=[secret(config.modal.secrets.service)])
@modal.concurrent(max_inputs=settings.max_concurrent_requests)
@modal.web_server(settings.port, startup_timeout=settings.startup_timeout_s)
def serve() -> None:
    subprocess.Popen([
        "vllm", "serve", os.environ["DW_VLLM_MODEL"], "--served-model-name", os.environ["DW_VLLM_NAME"],
        "--host", "0.0.0.0", "--port", str(settings.port), "--api-key", os.environ["DW_SERVICE_TOKEN"],
        "--dtype", config.model.dtype, "--max-model-len", str(settings.max_model_len), "--trust-remote-code",
        "--default-chat-template-kwargs", '{"enable_thinking": false}',
        "--enable-auto-tool-choice", "--tool-call-parser", config.model.tool_call_parser,
        "--mamba-ssm-cache-dtype", settings.ssm_cache_dtype,
        *(["--enforce-eager"] if config.rl.vllm_enforce_eager else []),
        *([] if config.rl.vllm_prefix_caching else ["--no-enable-prefix-caching"]),
    ])
