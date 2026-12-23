import json
import time
import uuid

from data import flat, said, shape, single

BLOCKED = ("functions", "logprobs", "top_logprobs", "audio", "web_search_options", "previous_response_id", "conversation", "background", "mcp_servers", "cachedContent")


def new(prefix):
    return prefix + uuid.uuid4().hex


def lines(raw):
    for line in raw.decode("utf-8", "replace").splitlines():
        if line.startswith("data:"):
            try:
                event = json.loads(line[5:])
            except ValueError:
                continue
            if isinstance(event, dict):
                yield event


def sse(events, named=True):
    return "".join((f"event: {e['type']}\n" if named else "") + f"data: {json.dumps(e)}\n\n" for e in events).encode()


class Chat:
    caps = ("max_tokens", "max_completion_tokens")

    @staticmethod
    def match(path):
        return path.endswith("/chat/completions")

    @staticmethod
    def streams(path, body):
        return bool(body.get("stream"))

    @staticmethod
    def parse(body):
        return single(body["messages"], None)

    @staticmethod
    def tool(body):
        choice, tools = body.get("tool_choice"), body["tools"]
        if isinstance(choice, dict) and choice.get("type") == "function":
            return choice["function"]["name"]
        return tools[0]["function"]["name"] if choice == "required" and len(tools) == 1 and tools[0].get("type") == "function" else None

    @staticmethod
    def json_mode(body):
        return (body.get("response_format") or {}).get("type", "text") != "text"

    @staticmethod
    def read(data):
        first, used = data["choices"][0], data.get("usage") or {}
        message = first.get("message") or {}
        calls = message.get("tool_calls") or []
        text = calls[0]["function"]["arguments"] if len(calls) == 1 else None if calls else flat(message.get("content"))
        return text, first.get("finish_reason") in (None, "stop", "tool_calls"), (used.get("prompt_tokens", 0), used.get("completion_tokens", 0)) if used else None

    @staticmethod
    def gather(raw):
        text, calls, ending, used = "", {}, None, None
        for event in lines(raw):
            used = event.get("usage") or used
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                text += delta.get("content") or ""
                for call in delta.get("tool_calls") or []:
                    calls[call.get("index", 0)] = calls.get(call.get("index", 0), "") + ((call.get("function") or {}).get("arguments") or "")
                ending = choice.get("finish_reason") or ending
        message = {"content": text, "tool_calls": [{"function": {"arguments": a}} for a in calls.values()]}
        return {"choices": [{"finish_reason": ending or "cut", "message": message}], "usage": used}

    @staticmethod
    def reply(label, tier, body, tool):
        message = {"role": "assistant", "content": None if tool else label, "refusal": None}
        if tool:
            message["tool_calls"] = [{"id": new("call_"), "type": "function", "function": {"name": tool, "arguments": label}}]
        return {"id": new("chatcmpl-ossify-"), "object": "chat.completion", "created": int(time.time()), "model": f"ossify-{tier}",
                "choices": [{"index": 0, "finish_reason": "tool_calls" if tool and body.get("tool_choice") == "required" else "stop", "logprobs": None, "message": message}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}

    @staticmethod
    def stream(label, tier, body, tool):
        whole = Chat.reply(label, tier, body, tool)
        first = whole["choices"][0]
        message = {k: v for k, v in first["message"].items() if k != "refusal"}
        if tool:
            message["tool_calls"] = [{"index": 0, **message["tool_calls"][0]}]
        base = {k: whole[k] for k in ("id", "created", "model")}
        base["object"] = "chat.completion.chunk"
        events = [{**base, "choices": [{"index": 0, "delta": message, "logprobs": None, "finish_reason": None}]},
                  {**base, "choices": [{"index": 0, "delta": {}, "logprobs": None, "finish_reason": first["finish_reason"]}]}]
        if (body.get("stream_options") or {}).get("include_usage"):
            events.append({**base, "choices": [], "usage": whole["usage"]})
        return sse(events, False) + b"data: [DONE]\n\n"


class Responses:
    caps = ("max_output_tokens",)

    @staticmethod
    def match(path):
        return path.endswith("/responses")

    streams = Chat.streams

    @staticmethod
    def parse(body):
        given = body["input"]
        return single([{"role": "user", "content": given}] if isinstance(given, str) else given, body.get("instructions"))

    @staticmethod
    def tool(body):
        choice, tools = body.get("tool_choice"), body["tools"]
        if isinstance(choice, dict) and choice.get("type") == "function":
            return choice["name"]
        return tools[0]["name"] if choice == "required" and len(tools) == 1 and tools[0].get("type") == "function" else None

    @staticmethod
    def json_mode(body):
        return ((body.get("text") or {}).get("format") or {}).get("type", "text") != "text"

    @staticmethod
    def read(data):
        used, calls = data.get("usage") or {}, [item for item in data["output"] if item.get("type") == "function_call"]
        text = calls[0]["arguments"] if len(calls) == 1 else None if calls else said(data)
        return text, data.get("status", "completed") == "completed", (used.get("input_tokens", 0), used.get("output_tokens", 0)) if used else None

    @staticmethod
    def gather(raw):
        return next((e["response"] for e in lines(raw) if e.get("type") == "response.completed"), {"output": [], "status": "cut"})

    @staticmethod
    def reply(label, tier, body, tool):
        if tool:
            item = {"id": new("fc_ossify"), "type": "function_call", "status": "completed", "call_id": new("call_"), "name": tool, "arguments": label}
        else:
            item = {"id": new("msg_ossify"), "type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": label, "annotations": [], "logprobs": []}]}
        return {"id": new("resp_ossify"), "object": "response", "created_at": int(time.time()), "status": "completed", "model": f"ossify-{tier}",
                "error": None, "incomplete_details": None, "instructions": None, "metadata": {}, "parallel_tool_calls": True, "temperature": None,
                "tool_choice": body.get("tool_choice") or "auto", "tools": body.get("tools") or [], "top_p": None, "output": [item],
                "usage": {"input_tokens": 0, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 0,
                          "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 0}}

    @staticmethod
    def stream(label, tier, body, tool):
        whole = Responses.reply(label, tier, body, tool)
        item = whole["output"][0]
        opened, at = {**whole, "status": "in_progress", "output": [], "usage": None}, {"item_id": item["id"], "output_index": 0}
        events = [{"type": "response.created", "response": opened}, {"type": "response.in_progress", "response": opened},
                  {"type": "response.output_item.added", "output_index": 0, "item": {**item, "status": "in_progress", **({"arguments": ""} if tool else {"content": []})}}]
        if tool:
            events += [{"type": "response.function_call_arguments.delta", **at, "delta": label}, {"type": "response.function_call_arguments.done", **at, "name": tool, "arguments": label}]
        else:
            part, at = item["content"][0], {**at, "content_index": 0}
            events += [{"type": "response.content_part.added", **at, "part": {**part, "text": ""}}, {"type": "response.output_text.delta", **at, "delta": label, "logprobs": []},
                       {"type": "response.output_text.done", **at, "text": label, "logprobs": []}, {"type": "response.content_part.done", **at, "part": part}]
        events += [{"type": "response.output_item.done", "output_index": 0, "item": item}, {"type": "response.completed", "response": whole}]
        return sse({**e, "sequence_number": i} for i, e in enumerate(events))


class Claude:
    caps = ()

    @staticmethod
    def match(path):
        return path.endswith("/messages")

    streams = Chat.streams

    @staticmethod
    def parse(body):
        return single(body["messages"], flat(body["system"]) if body.get("system") else None)

    @staticmethod
    def tool(body):
        choice, tools = body.get("tool_choice") or {}, body["tools"]
        if choice.get("type") == "tool":
            return choice["name"]
        return tools[0]["name"] if choice.get("type") == "any" and len(tools) == 1 else None

    @staticmethod
    def json_mode(body):
        return bool((body.get("output_config") or {}).get("format") or body.get("output_format"))

    @staticmethod
    def read(data):
        used = data.get("usage") or {}
        calls = [part["input"] for part in data["content"] if part.get("type") == "tool_use"]
        text = json.dumps(calls[0]) if len(calls) == 1 else None if calls else "".join(part["text"] for part in data["content"] if part.get("type") == "text")
        taken = sum(used.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        return text, data.get("stop_reason") in (None, "end_turn", "stop_sequence", "tool_use"), (taken, used.get("output_tokens", 0)) if used else None

    @staticmethod
    def gather(raw):
        parts, used, ending = {}, {}, "cut"
        for event in lines(raw):
            kind = event.get("type")
            if kind == "message_start":
                used.update(event["message"].get("usage") or {})
            elif kind == "content_block_start":
                parts[event["index"]] = [event["content_block"].get("type"), ""]
            elif kind == "content_block_delta":
                parts[event["index"]][1] += event["delta"].get("text") or event["delta"].get("partial_json") or ""
            elif kind == "message_delta":
                ending = event["delta"].get("stop_reason") or ending
                used.update({k: v for k, v in (event.get("usage") or {}).items() if v is not None})
        return {"content": [{"type": kind, "input": json.loads(text or "{}")} if kind == "tool_use" else {"type": kind, "text": text} for kind, text in parts.values()],
                "stop_reason": ending, "usage": used}

    @staticmethod
    def reply(label, tier, body, tool):
        part = {"type": "tool_use", "id": new("toolu_ossify"), "name": tool, "input": json.loads(label)} if tool else {"type": "text", "text": label}
        return {"id": new("msg_ossify"), "type": "message", "role": "assistant", "model": f"ossify-{tier}", "content": [part],
                "stop_reason": "tool_use" if tool else "end_turn", "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}

    @staticmethod
    def stream(label, tier, body, tool):
        whole = Claude.reply(label, tier, body, tool)
        part = whole["content"][0]
        return sse([{"type": "message_start", "message": {**whole, "content": [], "stop_reason": None}},
                    {"type": "content_block_start", "index": 0, "content_block": {**part, **({"input": {}} if tool else {"text": ""})}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": label} if tool else {"type": "text_delta", "text": label}},
                    {"type": "content_block_stop", "index": 0},
                    {"type": "message_delta", "delta": {"stop_reason": whole["stop_reason"], "stop_sequence": None}, "usage": {"output_tokens": 0}},
                    {"type": "message_stop"}])


class Gemini:
    caps = ()

    @staticmethod
    def match(path):
        return "/models/" in path and path.endswith((":generateContent", ":streamGenerateContent"))

    @staticmethod
    def streams(path, body):
        return ":streamGenerateContent" in path

    @staticmethod
    def parse(body):
        def words(turn):
            parts = turn["parts"] if isinstance(turn["parts"], list) else [turn["parts"]]
            return "".join(p["text"] for p in parts) if all(set(p) == {"text"} for p in parts) else None
        system, settings = body.get("systemInstruction") or body.get("system_instruction"), body.get("generationConfig") or {}
        if (settings.get("candidateCount") or 1) != 1 or settings.get("responseModalities") not in (None, ["TEXT"]) or settings.get("responseLogprobs"):
            return None
        turns = [{"role": "assistant" if t.get("role") == "model" else t.get("role") or "user", "content": words(t)} for t in body["contents"]]
        return single(turns, words(system) if system else None)

    @staticmethod
    def tool(body):
        return None

    @staticmethod
    def json_mode(body):
        return (body.get("generationConfig") or {}).get("responseMimeType", "text/plain") != "text/plain"

    @staticmethod
    def read(data):
        first, used = data["candidates"][0], data.get("usageMetadata") or {}
        text = "".join(p.get("text") or "" for p in first["content"]["parts"] if not p.get("thought"))
        return text, first.get("finishReason") in (None, "STOP"), (used.get("promptTokenCount", 0), used.get("candidatesTokenCount", 0) + used.get("thoughtsTokenCount", 0)) if used else None

    @staticmethod
    def gather(raw):
        parts, ending, used = [], "cut", {}
        for event in lines(raw):
            used = event.get("usageMetadata") or used
            for choice in (event.get("candidates") or [])[:1]:
                parts += (choice.get("content") or {}).get("parts") or []
                ending = choice.get("finishReason") or ending
        return {"candidates": [{"content": {"parts": parts}, "finishReason": ending}], "usageMetadata": used}

    @staticmethod
    def reply(label, tier, body, tool):
        return {"candidates": [{"content": {"parts": [{"text": label}], "role": "model"}, "finishReason": "STOP", "index": 0}],
                "usageMetadata": {"promptTokenCount": 0, "candidatesTokenCount": 0, "totalTokenCount": 0}, "modelVersion": f"ossify-{tier}", "responseId": new("ossify")}

    @staticmethod
    def stream(label, tier, body, tool):
        return sse([Gemini.reply(label, tier, body, tool)], False)


def of(path):
    return next((form for form in (Chat, Responses, Claude, Gemini) if form.match(path)), None)


def understand(form, body):
    try:
        if any(body.get(key) for key in BLOCKED) or body.get("n", 1) not in (None, 1):
            return None
        tool = form.tool(body) if body.get("tools") else None
        if body.get("tools") and not tool:
            return None
        found = form.parse(body)
        if not found:
            return None
        system, text, turns = found
        return "\n".join(filter(None, (system, shape(body)))), text, turns, tool
    except (KeyError, TypeError, AttributeError, IndexError):
        return None


def outcome(form, raw, streamed=False):
    try:
        text, done, used = form.read(form.gather(raw) if streamed else json.loads(raw))
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return None, None, True
    return (text.strip() or None if text else None), used and tuple(int(n or 0) for n in used), done
