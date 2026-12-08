import base64,json,struct,zlib, urllib.request,urllib.error
def solid(rgb):
 n=96
 def chunk(tag,b):
    x=tag+b
    return struct.pack("!I",len(b))+x+struct.pack("!I",zlib.crc32(x)&0xffffffff)
 data=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack("!2I5B",n,n,8,2,0,0,0))+chunk(b"IDAT",zlib.compress((b"\x00"+bytes(rgb)*n)*n))+chunk(b"IEND",b"")
 return "data:image/png;base64,"+base64.b64encode(data).decode()
out=[]
for label,rgb in [("red",(232,0,0)),("blue",(0,0,232))]:
 item={"model":"Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":solid(rgb)}},{"type":"text","text":"What single color fills this image? Reply with the English color name only."}]}],"chat_template_kwargs":{"enable_thinking":False},"temperature":0,"max_tokens":96}
 req=urllib.request.Request("http://127.0.0.1:19093/v1/chat/completions",json.dumps(item).encode(),{"Content-Type":"application/json"})
 try:
  with urllib.request.urlopen(req,timeout=45) as r: result=json.load(r)
  choice=result["choices"][0]
  message=choice["message"]
  txt=message.get("content") or ""
 except urllib.error.HTTPError as err:
  print(f"image request returned HTTP {err.code}");raise
 reply=txt.strip().lower().strip(" .!。")
 out.append({"expected":label,"passes":reply == label, "visible_chars":len(txt),
             "reasoning_chars":len(message.get("reasoning_content") or ""),
             "completion_tokens":(result.get("usage") or {}).get("completion_tokens"),
             "finish_reason":choice.get("finish_reason")})
print(json.dumps(out))
assert all(x["passes"] for x in out)
