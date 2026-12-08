"""Expose only inference routes on the existing tailnet address; admin UI stays on loopback."""
import argparse, http.client, importlib.util, ipaddress, json, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
GET={"/health", "/v1/models"}
POST={"/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"}
LIMIT=32*1024*1024
class Handler(BaseHTTPRequestHandler):
    # Close-delimited streams preserve each SSE frame, including when the upstream is chunked.
    protocol_version="HTTP/1.0"
    def request_proxy(self):
        media = self.client_address[0] == self.server.media_peer
        if getattr(self.server, "private_only", False) and not media:
            self.send_error(404); return
        allowed = GET if self.command=="GET" else (POST | {"/v1/responses"} if media else POST)
        if self.path not in allowed:
            self.send_error(404); return
        if self.headers.get("Transfer-Encoding"):
            self.send_error(400); return
        try:
            size=int(self.headers.get("Content-Length","0"))
        except ValueError:
            self.send_error(400); return
        if not 0<=size<=LIMIT or (self.command=="GET" and size!=0):
            self.send_error(413); return
        try:
            data=self.rfile.read(size) if size else None
        except (OSError,TimeoutError):
            self.send_error(408);return
        if size and (not data or len(data)!=size):
            self.send_error(400);return
        rewritten=False
        decoder = getattr(self.server, "decoder", None)
        if decoder is not None and media and self.path in ("/v1/chat/completions", "/v1/responses") and data:
            try:
                req = json.loads(data)
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                if decoder.expand_request(req, responses=self.path == "/v1/responses", vision=True, trusted_peer=media):
                    rewritten=True
                    data = json.dumps(req, ensure_ascii=False, separators=(",",":")).encode()
                    if len(data) > LIMIT:
                        self.send_error(413); return
            except (UnicodeError, ValueError, RecursionError) as e:
                body = json.dumps({"error":{"message":str(e) if isinstance(e, decoder.VideoError) else "Invalid media request JSON",
                                                "type":"invalid_request_error"}}).encode()
                self.send_response(400); self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body); return
        rt=http.client.HTTPConnection("127.0.0.1", self.server.upstream, timeout=300)
        sent=False
        try:
            req_headers={h:self.headers[h] for h in ("Content-Type","Authorization","X-Api-Key","Accept","anthropic-version") if h in self.headers}
            if media:
                req_headers["X-Poly-Media-Peer"] = "1"
                if not rewritten and self.command=="POST" and self.path=="/v1/responses":
                    proofs=self.headers.get_all("X-Strata-Bot-Prefix") or []
                    if len(proofs)==1 and len(proofs[0])<=260:
                        req_headers["X-Strata-Bot-Prefix"]=proofs[0]
            rt.request(self.command,self.path,data,req_headers);resp=rt.getresponse()
            self.send_response(resp.status)
            for h in ("Content-Type","Cache-Control","Content-Length","Retry-After","WWW-Authenticate"):
                if resp.getheader(h) is not None: self.send_header(h,resp.getheader(h))
            self.send_header("X-Accel-Buffering","no")
            self.end_headers(); sent=True
            while chunk:=resp.read1(16384):
                self.wfile.write(chunk);self.wfile.flush()
        except (OSError,http.client.HTTPException):
            if not sent: self.send_error(503,"Inference warming up")
        finally:
            rt.close()
    do_GET=request_proxy
    do_POST=request_proxy
    def setup(self):
        self.request.settimeout(310)
        super().setup()
    def log_message(self,fmt,*args):
        # Do not log prompts, headers, URLs or request errors.
        pass
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--host",required=True);a.add_argument("--port",type=int,required=True);a.add_argument("--upstream",type=int,required=True)
    a.add_argument("--media-peer",type=ipaddress.IPv4Address,default=os.environ.get("POLY_A8_MEDIA_PEER"))
    a.add_argument("--decoder",default=os.environ.get("POLY_A8_MEDIA_DECODER"))
    a.add_argument("--private-only",action="store_true")
    n=a.parse_args()
    decoder=None
    if n.decoder:
        spec=importlib.util.spec_from_file_location("poly_media_decoder",n.decoder)
        decoder=importlib.util.module_from_spec(spec); spec.loader.exec_module(decoder)
    if n.media_peer and n.media_peer not in ipaddress.IPv4Network("100.64.0.0/10"):
        a.error("--media-peer must be a Tailscale IPv4 address")
    with ThreadingHTTPServer((n.host,n.port),Handler) as server:
        server.upstream=n.upstream;server.media_peer=str(n.media_peer) if n.media_peer else None
        server.decoder=decoder;server.private_only=n.private_only
        server.serve_forever()
