"""Gemma 4 chat/media template with its native thinking and tool schema."""
from serve.frontend import ChatTemplate, TemplateRequestError
from serve.gemma_dialect import wants_thinking


class GemmaTextTemplate(ChatTemplate):
    native_gemma = True
    allow_images = False

    def _detect_caps(self):
        return {"supports_tools": True, "supports_tool_calls": True, "supports_system_role": True,
                "supports_parallel_tool_calls": True, "supports_preserve_reasoning": True}

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        for m in messages:
            content=m.get("content")
            if isinstance(content, list) and any(p.get("type") not in (("text","image") if self.allow_images else ("text",))
                                                 for p in content if isinstance(p,dict)):
                raise TemplateRequestError("Gemma does not support this media input")
        kwargs.update(bos_token="<bos>", eos_token="<eos>", enable_thinking=wants_thinking(kwargs))
        wrapped=[t if "function" in t else {"type":"function","function":t} for t in tools or []]
        return super().render(messages, wrapped, add_generation_prompt, **kwargs)
