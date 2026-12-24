"""MedGemma 2 E4B behind vLLM on Modal, reachable only as a Modal class (no public URL).

vLLM runs on localhost inside the container; chat() forwards an OpenAI-shaped request to it.
Callers in the same Modal workspace use ModalChatClient (services/llm/client.py), so no proxy
token or public endpoint is needed. Gemma 4's own tool-call and reasoning parsers are enabled
so the checker gets structured tool calls back.

Deploy: modal deploy -m services.llm.modal_app   (needs the "huggingface" Modal secret)
"""

import subprocess
import time

import modal

from services.llm.client import APP_NAME, MODEL_ID

MODEL_REVISION = "394ee9f08c07a240872abc64a7b63e0bb8cbc13b"
VLLM_VERSION = "0.35.0"
PORT = 8000
MAX_MODEL_LEN = 32768
# 40 GB+ each: E4B weights (~16 GB bf16) plus KV cache and audio encoder. Preference order; Modal
# falls back when a type has no capacity (24 GB A10G/L4 are too tight for 32k context).
GPU = ["L40S", "A100-40GB", "A100-80GB"]

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("clinical-scribe-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("clinical-scribe-vllm-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("ffmpeg")
    .uv_pip_install(f"vllm[audio]=={VLLM_VERSION}", "huggingface-hub[hf_xet]>=1.0", "httpx>=0.27")
    .env({"HF_HOME": "/root/.cache/huggingface", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("contracts", "services")
)


@app.cls(
    image=image,
    gpu=GPU,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[modal.Secret.from_name("huggingface")],
    scaledown_window=300,
    timeout=30 * 60,
    max_containers=1,  # caps spend: one GPU at most, ever
)
@modal.concurrent(max_inputs=32)
class MedGemma:
    @modal.enter()
    def start(self) -> None:
        import httpx

        cmd = [
            "vllm", "serve", MODEL_ID,
            "--revision", MODEL_REVISION,
            "--served-model-name", MODEL_ID,
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "--max-model-len", str(MAX_MODEL_LEN),
            "--gpu-memory-utilization", "0.90",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "gemma4",
            "--reasoning-parser", "gemma4",
            "--limit-mm-per-prompt", '{"image": 0, "audio": 1}',
            "--enable-prefix-caching",
            # JSON grammar allows unbounded whitespace; MedGemma filled it with newlines until
            # max_tokens on 7/97 eval notes. Compact JSON only (needs an explicit backend).
            "--structured-outputs-config", '{"backend": "xgrammar", "disable_any_whitespace": true}',
        ]  # fmt: skip
        self.proc = subprocess.Popen(cmd)
        deadline = time.monotonic() + 20 * 60
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited during startup with code {self.proc.returncode}")
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(2)
        raise TimeoutError("vLLM did not become healthy in 20 minutes")

    @modal.method()
    def chat(self, request: dict) -> dict:
        import httpx

        r = httpx.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=request, timeout=600)
        if r.status_code >= 400:
            raise RuntimeError(f"vLLM {r.status_code}: {r.text[:500]}")
        return r.json()

    @modal.exit()
    def stop(self) -> None:
        self.proc.terminate()
