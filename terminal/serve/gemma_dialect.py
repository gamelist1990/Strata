"""Gemma 4's channel and structured call dialect (pinned GGUF template)."""
import json
import math
import re

from serve.frontend import Event, ToolCall

OPEN_THOUGHT = "<|channel>thought\n"
OPEN_FINAL = "<|channel>final\n"
CLOSE_CHANNEL = "<channel|>"
CALL = "<|tool_call>"
CALL_END = "<tool_call|>"
RESULT = "<|tool_response>"
QUOTE = '<|"|>'
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,127}")
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_MAX = 32768


def wants_thinking(kwargs):
    return kwargs.get("enable_thinking", bool(kwargs.get("reasoning_effort"))) is True


def force_text(force):
    if force is None:
        return None
    m = re.fullmatch(r"<tool_call>\s*<function=([A-Za-z_][A-Za-z0-9_.-]{0,127})>\s*",force)
    return CALL+"call:"+(m[1]+"{" if m else "")


class _Args:
    def __init__(self, text):
        self.text=text
        self.i=0

    def space(self):
        while self.i<len(self.text) and self.text[self.i].isspace():
            self.i+=1

    def eat(self, word):
        self.space()
        if not self.text.startswith(word,self.i):
            return False
        self.i+=len(word)
        return True

    def need(self, word):
        if not self.eat(word):
            raise ValueError("malformed Gemma arguments")

    def word(self, expr):
        self.space()
        match=expr.match(self.text,self.i)
        if not match:
            raise ValueError("malformed Gemma arguments")
        self.i=match.end()
        return match[0]

    def string(self):
        if self.eat(QUOTE):
            end=self.text.find(QUOTE,self.i)
            if end<0:
                raise ValueError("unterminated Gemma string")
            ret=self.text[self.i:end]
            self.i=end+len(QUOTE)
            return ret
        self.space()
        if self.text[self.i:self.i+1]=='"':
            ret,end=json.JSONDecoder().raw_decode(self.text,self.i)
            self.i=end
            return ret
        raise ValueError("expected Gemma string")

    def value(self,depth=0):
        if depth>=16:
            raise ValueError("Gemma arguments too deep")
        self.space()
        if self.text.startswith((QUOTE,'"'),self.i):
            return self.string()
        if self.eat("{"):
            out={}
            if self.eat("}"):
                return out
            while True:
                self.space()
                k=self.string() if self.text.startswith((QUOTE,'"'),self.i) else self.word(_NAME)
                if k in out:
                    raise ValueError("repeated Gemma argument")
                self.need(":")
                out[k]=self.value(depth+1)
                if self.eat("}"): return out
                self.need(",")
        if self.eat("["):
            out=[]
            if self.eat("]"):
                return out
            while True:
                out.append(self.value(depth+1))
                if self.eat("]"):return out
                self.need(",")
        for key,val in (("true",True),("false",False),("null",None)):
            if self.eat(key):return val
        number=json.loads(self.word(_NUMBER))
        if isinstance(number,float) and not math.isfinite(number):
            raise ValueError("nonfinite Gemma argument")
        return number


def parse_call(body,declared):
    if len(body)>_MAX:
        return None
    try:
        p=_Args(body)
        p.need("call:")
        name=p.word(_NAME)
        if name not in declared:
            return None
        args=p.value()
        p.space()
        if p.i!=len(body) or not isinstance(args,dict):
            return None
        required=(declared[name].get("parameters") or {}).get("required") or []
        if not all(key in args for key in required):
            return None
        return ToolCall(name,args)
    except (ValueError,TypeError,RecursionError):
        return None


class GemmaOutputParser:
    accepts_prompt_tail = True

    def __init__(self,thinking=False,tools=None,prompt_tail="",**_kwargs):
        self.state="reasoning" if (prompt_tail.endswith(OPEN_THOUGHT) or prompt_tail.endswith("<|channel>thought")) else "content"
        self.allow_thinking=thinking
        self.declared={t["name"]:t for t in (tools or []) if isinstance(t,dict) and _NAME.fullmatch(str(t.get("name","")))}
        self.buf=""
        self.pending=False
        self.clean=True
        self.notes=[]
        self.refused=[]
        self.rescued=0
        self.stray_think=0
        self.unread=0
        self._dialect="gemma4"
        self.wrap_up="\n\nI have thought about this long enough; time to give my answer.\n"+CLOSE_CHANNEL+"\n"
        self.wrap_up_short="\n"+CLOSE_CHANNEL+"\n"

    def feed(self,text):
        self.buf+=text
        out=[]
        while self.buf:
            if self.state=="call":
                # The delimiter inside a quoted argument is data, not a
                # call boundary. Use the grammar to test possible endings.
                pos=0
                processed=False
                while (end:=self.buf.find(CALL_END,pos))>=0:
                    call=parse_call(self.buf[:end],self.declared)
                    if call is not None:
                        out.append(Event("tool_call",call=call))
                        self.buf=self.buf[end+len(CALL_END):]
                        self.state="content"
                        processed=True
                        break
                    pos=end+len(CALL_END)
                if processed:continue
                if len(self.buf)>_MAX:
                    self.buf=""
                    self.state="discard"
                    self.unread+=1
                break
            if self.state in ("discard","result"):
                self.buf=""
                break
            markers=(OPEN_THOUGHT,OPEN_FINAL,CLOSE_CHANNEL,CALL,RESULT)
            hits=[(self.buf.index(tag),tag) for tag in markers if tag in self.buf]
            if hits:
                i,tag=min(hits)
                if i:
                    kind="reasoning" if self.state=="reasoning" else "content"
                    if kind!="reasoning" or self.allow_thinking:
                        out.append(Event(kind,self.buf[:i]))
                self.buf=self.buf[i+len(tag):]
                if tag==OPEN_THOUGHT:self.state="reasoning"
                elif tag==CALL:self.state="call"
                elif tag==RESULT:self.state="result"
                else:self.state="content"
                continue
            keep=max((k for m in markers for k in range(1,min(len(m),len(self.buf)+1))
                      if self.buf.endswith(m[:k])),default=0)
            body=self.buf[:-keep] if keep else self.buf
            self.buf=self.buf[-keep:] if keep else ""
            kind="reasoning" if self.state=="reasoning" else "content"
            if body and (kind!="reasoning" or self.allow_thinking):
                out.append(Event(kind,body))
            break
        self.pending=self.state=="call" or bool(self.buf)
        self.clean=not self.pending
        return out

    def finish(self,_reason="stop"):
        if self.state=="call":self.unread+=1
        self.buf=""
        self.pending=False
        self.clean=True
        return []
