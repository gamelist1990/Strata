"""Nanbeige4.3 chat/tool/media template for Strata's unified native dense backend."""
from __future__ import annotations

from serve.frontend import ChatTemplate, TemplateRequestError

_OFF_EFFORTS = {"none", "off", "minimal", "disabled", "false", "0"}


def nanbeige_wants_thinking(kwargs: dict | None) -> bool:
    if not kwargs:
        return True
    if kwargs.get("enable_thinking") is False:
        return False
    raw = kwargs.get("reasoning_effort")
    if raw is not None and str(raw).strip().lower() in _OFF_EFFORTS:
        return False
    return True


class NanbeigeTextTemplate(ChatTemplate):
    native_gemma = False
    native_dense = True
    allow_images = False

    def _detect_caps(self):
        return {
            "supports_tools": True,
            "supports_tool_calls": True,
            "supports_system_role": True,
            "supports_parallel_tool_calls": True,
            "supports_preserve_reasoning": True,
        }

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        prepared = []
        for m in messages:
            content = m.get("content")
            if isinstance(content, list):
                new_parts = []
                for p in content:
                    if not isinstance(p, dict):
                        new_parts.append(p)
                        continue
                    ptype = p.get("type")
                    if ptype == "text":
                        new_parts.append(p)
                    elif ptype in ("image", "image_url"):
                        if not self.allow_images:
                            raise TemplateRequestError("Nanbeige4.3 does not have a vision projector loaded yet")
                        # Emit the single <|image|> placeholder so splice_soft_tokens splices 1..81 soft tokens
                        new_parts.append({"type": "text", "text": "<|image|>"})
                    else:
                        raise TemplateRequestError(f"Nanbeige4.3 does not support media type: {ptype}")
                mm = dict(m)
                mm["content"] = new_parts
                prepared.append(mm)
            else:
                prepared.append(m)

        kw = dict(kwargs)
        kw["enable_thinking"] = nanbeige_wants_thinking(kw)
        kw.setdefault("preserve_thinking", True)
        kw.setdefault("tool_call_format", "xml")
        wrapped = [t if "function" in t else {"type": "function", "function": t} for t in (tools or [])]
        return super().render(prepared, wrapped, add_generation_prompt, **kw)
