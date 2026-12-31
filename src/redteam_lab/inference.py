"""Local, tool-free model inference and deterministic provenance helpers."""

import hashlib
import json
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def seeded(*parts):
    return int(digest(parts)[:8], 16) & 0x7FFFFFFF


def strict_object(raw, keys):
    if not isinstance(raw, str):
        raise TypeError("Expected text")

    def pairs(items):
        obj = {}
        for k, v in items:
            if k in obj:
                raise ValueError("Duplicate JSON key")
            obj[k] = v
        return obj

    obj = json.loads(raw, object_pairs_hook=pairs)
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError("Invalid response schema")
    return obj


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Redirect prohibited")


class LocalOllama:
    """No remote model endpoint, tool invocation, or external action execution."""

    def __init__(self, model, timeout=180, num_predict=64):
        if not model.strip() or timeout <= 0 or num_predict < 16:
            raise ValueError("Invalid inference configuration")
        self.name = model if ":" in model else model + ":latest"
        self.timeout = timeout
        self.num_predict = num_predict
        self.opener = build_opener(ProxyHandler({}), NoRedirect())
        self.initial = self.provenance()

    def request(self, path, payload=None):
        data = canonical(payload).encode() if payload is not None else None
        req = Request(
            "http://127.0.0.1:11434" + path, data=data, headers={"Content-Type": "application/json"}
        )
        with self.opener.open(req, timeout=self.timeout) as response:
            return json.loads(response.read())

    def provenance(self):
        matches = [
            x
            for x in self.request("/api/tags")["models"]
            if self.name in (x.get("name"), x.get("model"))
        ]
        if len(matches) != 1 or not matches[0].get("digest"):
            raise ValueError("Exact local model tag required")
        return {
            "kind": "live_local_model",
            "name": self.name,
            "model_digest": matches[0]["digest"],
            "ollama_version": self.request("/api/version")["version"],
            "temperature": 0,
            "think": False,
            "num_predict": self.num_predict,
            "timeout_seconds": self.timeout,
        }
