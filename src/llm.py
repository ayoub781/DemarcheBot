"""Client minimal pour Ollama, avec mesure des tokens et de la latence."""
import time
import requests

import config


def chat(messages, tools=None, temperature=config.TEMPERATURE, seed=config.SEED):
    """Envoie une conversation au LLM local.

    Retourne un dict : text, tool_calls, prompt_tokens, completion_tokens, latency_s.
    """
    payload = {
        "model": config.LLM_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_predict": config.MAX_TOKENS,
            "num_ctx": config.NUM_CTX,
        },
    }
    if tools:
        payload["tools"] = tools

    t0 = time.perf_counter()
    r = requests.post(f"{config.OLLAMA_URL}/api/chat", json=payload, timeout=config.OLLAMA_TIMEOUT)
    r.raise_for_status()
    latency = time.perf_counter() - t0
    data = r.json()
    msg = data.get("message", {})
    return {
        "text": msg.get("content", ""),
        "tool_calls": msg.get("tool_calls", []) or [],
        "message": msg,
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "completion_tokens": data.get("eval_count", 0),
        "latency_s": round(latency, 3),
    }
