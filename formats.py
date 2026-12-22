import json
import time
import uuid

from data import flat, said

BLOCKED = ("stream", "tools", "functions", "logprobs", "top_logprobs", "audio", "web_search_options", "previous_response_id", "conversation", "background", "mcp_servers")


def single(messages, system):
    systems = [system] if system else []
    for m in messages:
        if m["role"] in ("system", "developer"):
            systems.append(flat(m["content"]))
    others = [m for m in messages if m["role"] not in ("system", "developer")]
    if len(others) != 1 or others[0]["role"] != "user" or None in systems:
        return None
    text = others[0]["content"]
    if isinstance(text, list) and not all(p.get("type") in ("text", "input_text") for p in text):
        return None
    text = flat(text)
    return ("\n".join(systems), text) if text else None


class Chat:
    path = "/chat/completions"
    caps = ("max_tokens", "max_completion_tokens")

    @staticmethod
    def parse(body):
        return single(body["messages"], None)

    @staticmethod
    def json_mode(body):
        return (body.get("response_format") or {}).get("type", "text") != "text"

    @staticmethod
    def finished(data):
        return data["choices"][0].get("finish_reason") in (None, "stop")

    @staticmethod
    def tokens(data):
        used = data["usage"]
        return int(used.get("prompt_tokens", 0)), int(used.get("completion_tokens", 0))

    @staticmethod
    def reply(label, tier):
        return {"id": f"chatcmpl-ossify-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()), "model": f"ossify-{tier}",
                "choices": [{"index": 0, "finish_reason": "stop", "logprobs": None, "message": {"role": "assistant", "content": label, "refusal": None}}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}


class Responses:
    path = "/responses"
    caps = ("max_output_tokens",)

    @staticmethod
    def parse(body):
        given = body["input"]
        return single([{"role": "user", "content": given}] if isinstance(given, str) else given, body.get("instructions"))

    @staticmethod
    def json_mode(body):
        return ((body.get("text") or {}).get("format") or {}).get("type", "text") != "text"

    @staticmethod
    def finished(data):
        return data.get("status", "completed") == "completed"

    @staticmethod
    def tokens(data):
        return int(data["usage"].get("input_tokens", 0)), int(data["usage"].get("output_tokens", 0))

    @staticmethod
    def reply(label, tier):
        return {"id": f"resp_ossify{uuid.uuid4().hex}", "object": "response", "created_at": int(time.time()), "status": "completed", "model": f"ossify-{tier}",
                "error": None, "incomplete_details": None, "instructions": None, "metadata": {}, "parallel_tool_calls": True, "temperature": None,
                "tool_choice": "auto", "tools": [], "top_p": None,
                "output": [{"id": f"msg_ossify{uuid.uuid4().hex}", "type": "message", "status": "completed", "role": "assistant",
                            "content": [{"type": "output_text", "text": label, "annotations": []}]}],
                "usage": {"input_tokens": 0, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 0,
                          "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 0}}


class Claude:
    path = "/messages"
    caps = ()

    @staticmethod
    def parse(body):
        system = body.get("system")
        return single(body["messages"], flat(system) if system else None)

    @staticmethod
    def json_mode(body):
        return bool(body.get("output_config") or body.get("output_format"))

    @staticmethod
    def finished(data):
        return data.get("stop_reason") in (None, "end_turn", "stop_sequence")

    @staticmethod
    def tokens(data):
        return int(data["usage"].get("input_tokens", 0)), int(data["usage"].get("output_tokens", 0))

    @staticmethod
    def reply(label, tier):
        return {"id": f"msg_ossify{uuid.uuid4().hex}", "type": "message", "role": "assistant", "model": f"ossify-{tier}",
                "content": [{"type": "text", "text": label}], "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0}}


def of(path):
    return next((f for f in (Chat, Responses, Claude) if path == f.path), None)


def understand(form, body):
    try:
        if any(body.get(key) for key in BLOCKED) or body.get("n", 1) not in (None, 1):
            return None
        return form.parse(body)
    except (KeyError, TypeError, AttributeError):
        return None


def outcome(form, raw):
    try:
        data = json.loads(raw)
    except ValueError:
        return None, None, True
    try:
        used = form.tokens(data)
    except (KeyError, TypeError, ValueError, AttributeError):
        used = None
    try:
        done = form.finished(data)
        text = said(data)
    except (KeyError, TypeError, IndexError, AttributeError):
        return None, used, True
    return (text.strip() or None if text else None), used, done
