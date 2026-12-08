import unittest
from serve.gemma_dialect import GemmaOutputParser, parse_call, force_text

class TestGemmaDialect(unittest.TestCase):
    tools=[{"name":"web_search","parameters":{"type":"object","required":["query"]}}]
    def test_thought_and_call_across_stream_chunks(self):
        p=GemmaOutputParser(thinking=True,tools=self.tools)
        wire='<|channel>thought\nNeed a source.<channel|><|tool_call>call:web_search{query:<|"|>weather <tool_call|> today<|"|>}<tool_call|><|tool_response>'
        out=[ev for c in wire for ev in p.feed(c)]+p.finish()
        self.assertEqual("".join(ev.text for ev in out if ev.kind=="reasoning"),"Need a source.")
        self.assertEqual([ev.call.arguments for ev in out if ev.kind=="tool_call"],[{"query":"weather <tool_call|> today"}])
        self.assertFalse(any(ev.kind=="content" for ev in out))
    def test_reject_incomplete_unknown_and_duplicate(self):
        d={x["name"]:x for x in self.tools}
        self.assertIsNone(parse_call('call:other{query:"no"}',d))
        self.assertIsNone(parse_call('call:web_search{query:"a",query:"b"}',d))
        self.assertIsNone(parse_call('call:web_search{extra:[]}',d))
        self.assertIsNone(parse_call('call:web_search{query:1e400}',d))
        p=GemmaOutputParser(tools=self.tools)
        self.assertFalse(p.feed('<|tool_call>call:web_search{query:"a"}'))
        self.assertFalse(p.finish())
    def test_named_force_and_no_thought_leak(self):
        self.assertEqual(force_text("<tool_call>\n<function=web_search>\n"),"<|tool_call>call:web_search{")
        p=GemmaOutputParser(tools=self.tools)
        out=p.feed("<|channel>thought\nprivate<channel|>hello")
        self.assertEqual("".join(ev.text for ev in out),"hello")
