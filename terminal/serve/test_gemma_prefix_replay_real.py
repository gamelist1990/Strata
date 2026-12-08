"""Opt-in full GPU replay check while no other Gemma process is running.

Invoke through the same exclusive maintenance lock as the serving launcher.
No externally sourced prompts, no HTTP listener, no profile/auth changes.
"""
import argparse
import hashlib
import json
import struct
import threading
import time

from serve.gemma_text_engine import GemmaTextEngine
from serve.gemma_tokenizer import GemmaTokenizer


def main():
    parser=argparse.ArgumentParser()
    for name in ("exe","gguf","tokenizer"):
        parser.add_argument(name)
    parser.add_argument("--fast-scoped",action="store_true")
    parser.add_argument("--prefill-chunk",type=int,choices=(16,128),default=16)
    args=parser.parse_args()
    tok=GemmaTokenizer(args.tokenizer)
    scope1,scope2=object(),object()
    engine=GemmaTextEngine(args.exe,args.gguf,8192,4,full_kv_budget_mib=512,
                           prefix_cache_mib=48,local_snapshot_mib=96,
                           prefill_chunk=args.prefill_chunk,prefix_wmma=args.fast_scoped)
    prompt=[tok.bos_id]+tok.encode(
        ("The rain turned silver over the lake. " * 115)+
        "\nDescribe the lake in a sentence and then suggest two names.")
    assert 768<len(prompt)<1536
    def text(name,ids,scope,temperature):
        start=time.monotonic()
        first=None
        tokens=[]
        for item in engine.generate(ids,24,dict(seed=634,temperature=temperature,top_p=.94),
                                    threading.Event(),trusted_prefix_scope=scope):
            if item is not None:
                first=first or time.monotonic()
                tokens.append(item)
        data=dict(case=name,tokens=len(tokens),
                  hash=hashlib.sha256(struct.pack(f"<{len(tokens)}I",*tokens)).hexdigest(),
                  reused=engine.last["reused"],ttft_ms=round((first-start)*1000,1))
        print(json.dumps(data),flush=True)
        return data
    try:
        cold=text("scoped cold",prompt,scope1,0)
        warm=text("scoped replay",prompt,scope1,0)
        outsider=text("different scoped session",prompt,scope2,0)
        no_scope=text("unscoped session",prompt,None,0)
        modified=prompt.copy();modified[22]=tok.encode("snow")[0]
        altered=text("altered prefix",modified,scope1,0)
        samples=[text("scoped sampled replay",prompt,scope1,.72),
                 text("other scoped sampled replay",prompt,scope2,.72)]
        assert cold["tokens"]>0 and warm["reused"]==(len(prompt)-1)//256*256
        assert cold["reused"]==outsider["reused"]==no_scope["reused"]==altered["reused"]==0
        assert cold["hash"]==warm["hash"]==outsider["hash"]
        assert samples[0]["hash"]==samples[1]["hash"]
        if args.fast_scoped:
            assert outsider["hash"]==no_scope["hash"]
            assert outsider["ttft_ms"]<=no_scope["ttft_ms"]*1.15
        assert warm["ttft_ms"]<cold["ttft_ms"]*.70
    finally:
        engine.close()


if __name__=="__main__":
    main()
