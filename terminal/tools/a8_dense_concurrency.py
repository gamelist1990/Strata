"""Compare one vs four concurrent synthetic chat requests on the same loopback service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier
import time
from urllib.request import Request, urlopen

PROMPTS = (
    "図書館の移動サービスを改善する案を、担当者向けに具体例つきで長めに説明してください。",
    "Write a complete Python LRU cache and describe eviction and update behavior with examples.",
    "Explain in detail how to plan a community garden, including watering and seasonal maintenance.",
    "架空の地域の交通案内を作り、時刻表や乗換の考え方を初心者向けに詳しく説明してください。",
)

def summarize(rows):
    total = sum(r["output_tokens"] for r in rows)
    end = max(r["finished"] for r in rows)
    start = min(r["started"] for r in rows)
    first = min(r["first_token"] for r in rows)
    return {
        "concurrency": len(rows),
        "total_generated": total,
        "aggregate_end_to_end_tps": round(total / max(end-start, 1e-6), 2),
        "aggregate_generation_window_tps": round(total / max(end-first, 1e-6), 2),
        "generation_windows_overlap": len(rows)==1 or max(r["first_token"] for r in rows)<min(r["finished"] for r in rows),
        "requests": [
            {"ttft_ms":round((r["first_token"]-r["started"])*1000),
             "tokens":r["output_tokens"],"input_tokens":r["input_tokens"],
             "first_visible_ms":round((r["first_visible"]-r["started"])*1000) if r.get("first_visible") else None,
             "cached_tokens":r["cached_tokens"],"engine_decode_tps":r["engine_decode_tps"],
             "client_visible_tokens_per_second_after_first":round(max(r["output_tokens"]-1,0)/max(r["finished"]-r["first_token"],1e-6),2)}
            for r in rows
        ],
    }

def call(base, model, prompt, index, barrier):
    body={"model":model,"messages":[{"role":"user","content":prompt}],
          "temperature":0,"seed":42+index,"max_tokens":96,"stream":True,"stream_options":{"include_usage":True},
          "chat_template_kwargs":{"enable_thinking":False}}
    rq=Request(base+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    barrier.wait(timeout=10)
    started=time.monotonic()
    first=None
    usage={}
    first_visible=None
    events=0
    timings={}
    with urlopen(rq,timeout=90) as resp:
        for line in resp:
            line=line.decode().strip()
            if not line.startswith("data:"):
                continue
            raw=line[5:].strip()
            if raw=="[DONE]":
                break
            item=json.loads(raw)
            events+=1
            if item.get("error"):
                raise RuntimeError("inference returned an SSE error")
            for choice in item.get("choices") or []:
                delta=choice.get("delta") or {}
                if first is None and (delta.get("content") or delta.get("reasoning_content")):
                    first=time.monotonic()
                if first_visible is None and delta.get("content"):
                    first_visible=time.monotonic()
            usage=item.get("usage") or usage
            timings=item.get("timings") or timings
    output = usage.get("completion_tokens") or timings.get("predicted_n")
    in_tokens = usage.get("prompt_tokens") or timings.get("prompt_n")
    if first is None or not output:
        raise RuntimeError(f"incomplete SSE: events={events}, token_event={first is not None}, "
                           f"visible_event={first_visible is not None}, usage_fields={sorted(usage)}, "
                           f"timing_fields={sorted(timings)}")
    return dict(started=started,first_token=first,finished=time.monotonic(),
                output_tokens=output,input_tokens=in_tokens,first_visible=first_visible,
                cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                engine_decode_tps=timings.get("predicted_per_second"))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=19093)
    p.add_argument("--parallel", type=int, choices=(1,4), required=True)
    p.add_argument("--nonce", required=True, help="fresh run label to prevent prefix reuse")
    a=p.parse_args()
    base=f"http://127.0.0.1:{a.port}"
    with urlopen(base+"/v1/models",timeout=5) as f:
        model=json.load(f)["data"][0]["id"]
    b=Barrier(a.parallel)
    with ThreadPoolExecutor(a.parallel) as ex:
        futures=[ex.submit(call,base,model,f"Request {a.nonce}/{i}: {PROMPTS[i]}",i,b) for i in range(a.parallel)]
        rows=[f.result() for f in futures]
    print(json.dumps(summarize(rows),ensure_ascii=False))
if __name__=="__main__":
    main()
