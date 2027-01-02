"""
Chat model selection. Groq is the default. LLM_BACKEND=local runs a small
quantized model on CPU through llama.cpp (see requirements-local.txt).
"""

import os
import threading
import time
from typing import Any, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

GROQ_MODEL = "openai/gpt-oss-120b"
LOCAL_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
LOCAL_REVISION = "91cad51170dc346986eccefdc2dd33a9da36ead9"
LOCAL_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
LOCAL_MODEL = "Qwen2.5-1.5B-Instruct (Q4_K_M)"
LOCAL_CTX = 4096
LOCAL_MAX_TOKENS = 200

_ROLES = {"system": "system", "human": "user"}
_loaded = {}
_clients = {}
_lock = threading.Lock()
# One llama.cpp context cannot serve two generations at once.
_generate_lock = threading.Lock()


def env_number(name, default):
    try:
        value = float(os.getenv(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


def backend_name(backend=None):
    name = (backend or os.getenv("LLM_BACKEND") or "groq").strip().lower()
    if name not in ("groq", "local"):
        raise ValueError(f"Unknown LLM_BACKEND '{name}'. Use 'groq' or 'local'.")
    return name


def model_name(backend=None):
    if backend_name(backend) == "local":
        path = os.getenv("LOCAL_MODEL_PATH")
        return os.path.basename(path) if path else LOCAL_MODEL
    return os.getenv("LLM_MODEL") or GROQ_MODEL


def load_local_model():
    path = os.getenv("LOCAL_MODEL_PATH")
    if not path:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(LOCAL_REPO, LOCAL_FILE, revision=LOCAL_REVISION)
    with _lock:
        if path not in _loaded:
            try:
                from llama_cpp import Llama
            except ImportError as e:
                raise RuntimeError("The local backend needs llama-cpp-python. See requirements-local.txt.") from e
            _loaded[path] = Llama(model_path=path, n_ctx=LOCAL_CTX, n_threads=os.cpu_count(), seed=7, verbose=False)
        return _loaded[path]


class LocalChat(BaseChatModel):
    """Greedy decoding on a local llama.cpp model."""

    model: Any = None
    max_tokens: int = LOCAL_MAX_TOKENS

    @property
    def _llm_type(self) -> str:
        return "local-llama-cpp"

    def _generate(self, messages, stop: Optional[List[str]] = None, run_manager=None, **kwargs):
        payload = [{"role": _ROLES.get(m.type, "assistant"), "content": m.content} for m in messages]
        options = dict(messages=payload, temperature=0.0, max_tokens=kwargs.get("max_tokens") or self.max_tokens,
                       stop=stop or None)
        timeout = kwargs.get("timeout")
        deadline = None if timeout is None else time.monotonic() + timeout
        if not _generate_lock.acquire(timeout=-1 if timeout is None else max(timeout, 0)):
            raise TimeoutError("Timed out waiting for the local model.")
        try:
            if deadline is None:
                out = self.model.create_chat_completion(**options)
            else:
                out = self._until(deadline, options)
        finally:
            _generate_lock.release()
        choice = out["choices"][0]
        usage = out.get("usage", {})
        prompt, completion = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        message = AIMessage(
            content=(choice["message"].get("content") or "").strip(),
            response_metadata={"finish_reason": choice.get("finish_reason")},
            usage_metadata={"input_tokens": prompt, "output_tokens": completion, "total_tokens": prompt + completion},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _until(self, deadline, options):
        """Stream tokens so generation can stop at the deadline."""
        parts, finish, stream = [], None, self.model.create_chat_completion(**options, stream=True)
        try:
            for chunk in stream:
                choice = chunk["choices"][0]
                parts.append(choice.get("delta", {}).get("content") or "")
                finish = choice.get("finish_reason") or finish
                if finish is None and time.monotonic() > deadline:
                    raise TimeoutError("The local model took too long.")
        finally:
            close = getattr(stream, "close", None)
            if close:
                close()
        return {"choices": [{"message": {"content": "".join(parts)}, "finish_reason": finish}]}


def get_chat_model(backend=None, model=None, max_tokens=None, **groq_options):
    if backend_name(backend) == "local":
        return LocalChat(model=load_local_model(), max_tokens=max_tokens or LOCAL_MAX_TOKENS)
    from langchain_groq import ChatGroq

    return ChatGroq(model=model or model_name("groq"), temperature=0, api_key=os.getenv("GROQ_API_KEY"),
                    **groq_options)


def shared_chat_model(model=None, max_tokens=None):
    """One client per process for the app and API, with a per-call timeout."""
    if backend_name() == "local":
        return get_chat_model("local", max_tokens=max_tokens)
    model = model or model_name("groq")
    key = (model, os.getenv("GROQ_API_KEY"), os.getenv("GROQ_API_BASE"))
    with _lock:
        if key not in _clients:
            _clients[key] = get_chat_model("groq", model=model, timeout=env_number("LLM_TIMEOUT_S", 30.0),
                                           max_retries=1)
        return _clients[key]


def is_timeout(error):
    return isinstance(error, TimeoutError) or "Timeout" in type(error).__name__
