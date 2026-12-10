"""Verify live incremental tool-call delta streaming for both Responses API and Messages API."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.frontend import OutputParser, anthropic_tools  # noqa: E402
import serve.responses as R  # noqa: E402

PATCH = "*** Begin Patch\n*** Update File: app.py\n@@\n-old_line()\n+new_line()\n*** End Patch"


def _feed_char_by_char(parser: OutputParser, text: str):
    events = []
    for ch in text:
        events.extend(parser.feed(ch))
    events.extend(parser.finish())
    return events


class ToolDeltaStreamingTests(unittest.TestCase):
    def test_responses_custom_apply_patch_streams_live_input_and_patch_param(self):
        for param_name in ("input", "patch"):
            req = {
                "model": "m",
                "tools": [{"type": "custom", "name": "apply_patch", "description": "Edit files."}],
            }
            tools, names, _ = R.request_tools(req)
            parser = OutputParser(thinking=True, tools=tools, stream_tools=True, recover=True)
            asm = R.Assembler(req, "m", 10, names, False)
            raw = (
                f"</think>\n\n<tool_call>\n<function=apply_patch>\n"
                f"<parameter={param_name}>\n{PATCH}\n</parameter>\n</function>\n</tool_call>"
            )
            deltas = []
            done_input = None
            for ev in _feed_char_by_char(parser, raw):
                for re in asm.feed(ev):
                    if re["type"] == "response.custom_tool_call_input.delta":
                        deltas.append(re["delta"])
                    elif re["type"] == "response.custom_tool_call_input.done":
                        done_input = re["input"]
            self.assertGreater(len(deltas), 20, f"param={param_name} should stream incrementally")
            self.assertEqual("".join(deltas), PATCH)
            self.assertEqual(done_input, PATCH)

    def test_responses_function_nullable_string_streams_live_and_preserves_null(self):
        req = {
            "model": "m",
            "tools": [
                {
                    "type": "function",
                    "name": "edit",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "old_str": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                            "new_str": {"type": ["string", "null"]},
                        },
                    },
                }
            ],
        }
        tools, names, _ = R.request_tools(req)
        parser = OutputParser(thinking=True, tools=tools, stream_tools=True, recover=True)
        asm = R.Assembler(req, "m", 10, names, False)
        raw = (
            "</think>\n\n<tool_call>\n<function=edit>\n"
            "<parameter=path>\napp.py\n</parameter>\n"
            "<parameter=old_str>\nnull\n</parameter>\n"
            f"<parameter=new_str>\n{PATCH}\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        deltas = []
        done_args = None
        for ev in _feed_char_by_char(parser, raw):
            for re in asm.feed(ev):
                if re["type"] == "response.function_call_arguments.delta":
                    deltas.append(re["delta"])
                elif re["type"] == "response.function_call_arguments.done":
                    done_args = re["arguments"]
        self.assertGreater(len(deltas), 20)
        parsed = json.loads("".join(deltas))
        self.assertEqual(parsed, {"path": "app.py", "old_str": None, "new_str": PATCH})
        self.assertEqual(json.loads(done_args), parsed)

    def test_anthropic_input_schema_and_undeclared_stream_live(self):
        # 1) Direct input_schema (without anthropic_tools normalization) + nullable string
        direct_tools = [
            {
                "name": "apply_patch",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "input": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    },
                },
            }
        ]
        raw = f"</think>\n\n<tool_call>\n<function=apply_patch>\n<parameter=input>\n{PATCH}\n</parameter>\n</function>\n</tool_call>"
        parser = OutputParser(thinking=True, tools=direct_tools, stream_tools=True, recover=True)
        chunks = [ev.text for ev in _feed_char_by_char(parser, raw) if ev.kind == "tool_args"]
        self.assertGreater(len(chunks), 20)
        self.assertEqual(json.loads("".join(chunks)), {"input": PATCH})

        # 2) Deferred/empty input_schema via anthropic_tools: undeclared string streams live, JSON literals stay typed
        anth_req = {
            "tools": [
                {
                    "name": "apply_patch",
                    "description": "Edit files",
                    "input_schema": {"type": "object"},
                }
            ]
        }
        norm_tools, _ = anthropic_tools(anth_req)
        raw_mixed = (
            "</think>\n\n<tool_call>\n<function=apply_patch>\n"
            f"<parameter=patch>\n{PATCH}\n</parameter>\n"
            "<parameter=dry_run>\ntrue\n</parameter>\n"
            "<parameter=meta>\n{\"k\": 1}\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        parser2 = OutputParser(thinking=True, tools=norm_tools, stream_tools=True, recover=True)
        chunks2 = [ev.text for ev in _feed_char_by_char(parser2, raw_mixed) if ev.kind == "tool_args"]
        self.assertGreater(len(chunks2), 20)
        self.assertEqual(json.loads("".join(chunks2)), {"patch": PATCH, "dry_run": True, "meta": {"k": 1}})

    def test_responses_function_json_object_streams_live_before_close(self):
        req = {
            "model": "m",
            "tools": [
                {
                    "type": "function",
                    "name": "create",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                    },
                }
            ],
        }
        tools, names, _ = R.request_tools(req)
        parser = OutputParser(thinking=True, tools=tools, stream_tools=True, recover=True)
        asm = R.Assembler(req, "m", 10, names, False)
        body = '{"path": "config.js", "content": "export const VERSION = 1;\\nexport const DEBUG = false;\\n"}'
        raw_head = f"</think>\n\n<tool_call>\n<function=create>\n{body}"
        deltas = []
        done_args = None
        for ch in raw_head:
            for ev in parser.feed(ch):
                for re in asm.feed(ev):
                    if re["type"] == "response.function_call_arguments.delta":
                        deltas.append(re["delta"])
                    elif re["type"] == "response.function_call_arguments.done":
                        done_args = re["arguments"]
        self.assertGreater(len(deltas), 10, "JSON-object tool args must stream live before </function>")
        for ch in "\n</function>\n</tool_call>":
            for ev in parser.feed(ch):
                for re in asm.feed(ev):
                    if re["type"] == "response.function_call_arguments.delta":
                        deltas.append(re["delta"])
                    elif re["type"] == "response.function_call_arguments.done":
                        done_args = re["arguments"]
        for ev in parser.finish():
            for re in asm.feed(ev):
                if re["type"] == "response.function_call_arguments.delta":
                    deltas.append(re["delta"])
                elif re["type"] == "response.function_call_arguments.done":
                    done_args = re["arguments"]
        expected = json.loads(body)
        self.assertEqual(json.loads("".join(deltas)), expected)
        self.assertEqual(json.loads(done_args), expected)


if __name__ == "__main__":
    unittest.main()
