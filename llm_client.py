"""统一模型接口：不处理提示词、会话状态或终端显示。"""
from dataclasses import dataclass
from typing import Iterator
from langchain_openai import ChatOpenAI
from config import Config


class ModelError(RuntimeError):
    """对外暴露不包含密钥或请求正文的错误。"""


class OllamaError(ModelError):
    """Structured local transport diagnostics without request or response bodies."""

    def __init__(self, message, *, model, url, http_status=None, kind="model_runtime_error"):
        super().__init__(message)
        self.model = model
        self.url = url
        self.http_status = http_status
        self.kind = kind


def _safe_error(exc):
    # 输出底层异常诊断信息，不打印密钥和请求正文
    cause = exc
    visited = set()

    print("\n========== API 异常诊断 ==========")

    while cause is not None and id(cause) not in visited:
        visited.add(id(cause))

        print(f"[DEBUG] 异常类型: {type(cause).__name__}")

        errno = getattr(cause, "errno", None)
        if errno is not None:
            print(f"[DEBUG] 错误码: {errno}")

        winerror = getattr(cause, "winerror", None)
        if winerror is not None:
            print(f"[DEBUG] Windows 错误码: {winerror}")

        # 识别常见网络故障，不直接输出原始异常内容
        message = str(cause).lower()

        if "certificate_verify_failed" in message:
            print("[DEBUG] TLS 证书验证失败")
        elif "getaddrinfo" in message:
            print("[DEBUG] DNS 域名解析失败")
        elif "connection reset" in message:
            print("[DEBUG] 网络连接被重置")

        cause = cause.__cause__ or cause.__context__

    print("=================================\n")

    # 保留原有的异常处理逻辑
    status = getattr(exc, "status_code", None)

    hints = {
        401: "认证失败，请检查 API Key",
        403: "无访问权限",
        404: "模型或接口不存在，请检查模型名和 Base URL",
        429: "请求受限或额度不足",
        400: "请求参数不被模型支持",
        402: "余额不足"
    }

    if status in hints:
        return ModelError(hints[status])

    if "timeout" in type(exc).__name__.lower():
        return ModelError("模型请求超时，请检查网络或 TIMEOUT")

    return ModelError(
        f"模型调用失败（{type(exc).__name__}），"
        "请检查网络及模型配置"
    )



def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return ''.join(x if isinstance(x, str) else x.get('text', '')
                       for x in content if isinstance(x, str) or
                       (isinstance(x, dict) and x.get('type') == 'text' and isinstance(x.get('text'), str)))
    return ''


@dataclass
class ModelResult:
    text: str
    model: str | None
    usage: dict


class LLMClient:
    def __init__(self, config=None, model=None):
        self.config = config if config is not None else Config()
        # model 参数用于无网络单元测试；正常运行时创建 ChatOpenAI。
        try:
            self.model = model if model is not None else ChatOpenAI(
                model=self.config.model_name, api_key=self.config.api_key,
                base_url=self.config.base_url, temperature=self.config.temperature,
                timeout=self.config.timeout, max_retries=2)
        except Exception as exc:
            raise _safe_error(exc) from None

    def invoke(self, messages) -> ModelResult:
        try:
            response = self.model.invoke(messages)
            text = _text(response.content)
            if not text.strip():
                raise ModelError('模型未返回可见正文')
            meta = getattr(response, 'response_metadata', {}) or {}
            return ModelResult(text, meta.get('model_name') or meta.get('model'),
                               getattr(response, 'usage_metadata', None) or meta.get('token_usage') or {})
        except ModelError:
            raise
        except Exception as exc:
            raise _safe_error(exc) from None

    def stream(self, messages) -> Iterator[str]:
        try:
            has_text = False
            for chunk in self.model.stream(messages):
                text = _text(chunk.content)
                if text:
                    has_text = has_text or bool(text.strip())
                    yield text
            if not has_text:
                raise ModelError('模型未返回可见正文')
        except ModelError:
            raise
        except Exception as exc:
            raise _safe_error(exc) from None


class OllamaClient:
    """Native local structured inference for resumable QA campaigns."""

    def __init__(self, model_name="qwen3.5:9b", endpoint="http://127.0.0.1:11434",
                 *, timeout=90, transport=None):
        from urllib.parse import urlsplit

        import httpx

        url = urlsplit(endpoint)
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1", "localhost"}
                or url.username is not None or url.password is not None or url.query or url.fragment
                or url.path not in {"", "/"} or not url.port or not 1 <= timeout <= 300):
            raise ValueError("Ollama requires a plain local loopback endpoint and a bounded timeout")
        if not model_name or model_name.endswith(("-cloud", ":cloud")) or "/" in model_name:
            raise ValueError("Choose a locally installed Ollama model")
        self.model_name = model_name
        self.http = httpx.Client(base_url=endpoint, timeout=httpx.Timeout(timeout, connect=5),
                                 trust_env=False, follow_redirects=False, transport=transport)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.http.close()

    def _request(self, method, route, *, with_status=False, **kwargs):
        import httpx

        url = str(self.http.base_url.join(route))
        response = None
        try:
            response = self.http.request(method, route, **kwargs)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            status = response.status_code if response is not None else None
            raise OllamaError(
                f"Ollama {route}: {type(exc).__name__}" + (f" HTTP {status}" if status is not None else ""),
                model=self.model_name, url=url, http_status=status,
            ) from exc
        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaError(
                f"Ollama {route}: expected a JSON response",
                model=self.model_name, url=url, http_status=response.status_code, kind="structured_output_error",
            ) from exc
        if not isinstance(data, dict):
            raise OllamaError(
                f"Ollama {route}: expected a JSON object",
                model=self.model_name, url=url, http_status=response.status_code, kind="structured_output_error",
            )
        return (data, response.status_code) if with_status else data

    def identity(self):
        import re

        version = self._request("GET", "/api/version").get("version")
        models = self._request("GET", "/api/tags").get("models", [])
        info = next((row for row in models if row.get("name") == self.model_name), {})
        digest = info.get("digest", "").removeprefix("sha256:")
        if not version or not re.fullmatch(r"[a-f0-9]{64}", digest) or not info.get("size") or info.get("remote_host"):
            raise ModelError(f"Locally installed model with a digest required: {self.model_name}")
        return {"model": self.model_name, "model_revision": digest, "ollama_version": version}

    def processes(self):
        return self._request("GET", "/api/ps").get("models", [])

    def structured(self, messages, schema, *, seed, context, output_tokens):
        from time import perf_counter

        start = perf_counter()
        data, status = self._request("POST", "/api/chat", with_status=True, json={
            "model": self.model_name, "messages": messages, "format": schema, "think": False,
            "stream": False, "keep_alive": "5m", "options": {
                "temperature": 0, "seed": seed, "num_ctx": context, "num_predict": output_tokens,
            },
        })
        if isinstance(data.get("error"), str):
            raise OllamaError(
                "Ollama reported an application error", model=self.model_name,
                url=str(self.http.base_url.join("/api/chat")), http_status=status,
            )
        message = data.get("message") or {}
        if not isinstance(message, dict):
            raise OllamaError(
                "Ollama returned an invalid message container", model=self.model_name,
                url=str(self.http.base_url.join("/api/chat")), http_status=status, kind="structured_output_error",
            )
        return {"text": message.get("content"), "model": data.get("model"),
                "done": data.get("done"), "done_reason": data.get("done_reason"),
                "input_tokens": data.get("prompt_eval_count"), "output_tokens": data.get("eval_count"),
                "elapsed_seconds": perf_counter()-start, "load_ns": data.get("load_duration"), "http_status": status}
