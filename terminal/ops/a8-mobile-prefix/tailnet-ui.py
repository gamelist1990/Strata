import base64, hashlib, hmac, http.client, ipaddress, json, os, re, secrets, subprocess, sys, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from serve.gemma_prefix_scope import _message, load_prefix_key

bind, owner = sys.argv[1:] if __name__=="__main__" else ("127.0.0.1","test")
prefix_key = load_prefix_key(os.environ["STRATA_GEMMA_PREFIX_KEYFILE"]) if __name__=="__main__" else None
_AUD="a8-mobile-ui"
_LEASE="x-strata-mobile-lease"
_PROOF="x-strata-internal-prefix"

class MobilePrefixLease:
    def __init__(self,key,clock=time.time):
        self.key=key
        self.clock=clock

    def _mac(self,text):
        return hmac.digest(self.key,text.encode("ascii"),"sha256").hex()

    def issue(self,peer):
        expires=int(self.clock())+21600
        nonce=secrets.token_hex(32)
        tag=self._mac(f"mobile-lease-v1\n{peer}\n{expires}\n{nonce}")
        return f"v1.{expires}.{nonce}.{tag}"

    def proof(self,lease,peer,path,body):
        if path!="/v1/chat/completions" or not isinstance(lease,str) or len(lease)>154:
            return None
        parts=lease.split(".")
        if len(parts)!=4 or parts[0]!="v1":
            return None
        _,expires,session,tag=parts
        if (not re.fullmatch(r"[1-9][0-9]{0,11}",expires) or
                not all(re.fullmatch(r"[a-f0-9]{64}",v) for v in (session,tag))):
            return None
        if int(expires)<=int(self.clock()):
            return None
        expected=self._mac(f"mobile-lease-v1\n{peer}\n{expires}\n{session}")
        if not hmac.compare_digest(tag,expected):
            return None
        uid=self._mac(f"mobile-principal-v1\n{peer}")
        sid=self._mac(f"mobile-session-v1\n{peer}\n{session}")
        stamp=str(int(self.clock()))
        nonce=secrets.token_hex(16)
        proof=hmac.digest(self.key,_message(_AUD,path,stamp,nonce,uid,sid,body),"sha256").hex()
        return ".".join(("v1",stamp,nonce,uid,sid,proof))

leases=MobilePrefixLease(prefix_key) if prefix_key is not None else None
listen_port, upstream_port = 8180, 19093
origin = f"http://{bind}:{listen_port}"
upstream_origin = f"http://127.0.0.1:{upstream_port}"
tailnet = ipaddress.ip_network("100.64.0.0/10")
hop = {"connection","keep-alive","proxy-authenticate","proxy-authorization",
       "te","trailer","transfer-encoding","upgrade","host","x-forwarded-for","forwarded"}

mobile = Path(__file__).with_name("mobile.html").read_bytes()
def asset_hash(tag):
    payload = mobile.split(b"<"+tag+b">",1)[1].split(b"</"+tag+b">",1)[0]
    return "sha256-"+base64.b64encode(hashlib.sha256(payload).digest()).decode()
mobile_csp = ("default-src 'none'; connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'; "
              "script-src '"+asset_hash(b"script")+"'; style-src '"+asset_hash(b"style")+"'")

class Proxy(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def setup(self):
        self.request.settimeout(20)
        super().setup()
    def log_message(self, *a):
        pass
    def allowed(self):
        try:
            ip = ipaddress.ip_address(self.client_address[0])
            if ip not in tailnet:
                return False
            result = subprocess.run(["tailscale","whois","--json",str(ip)],timeout=2,
                                    capture_output=True,check=True)
            return json.loads(result.stdout).get("UserProfile",{}).get("LoginName") == owner
        except (ValueError, OSError, subprocess.SubprocessError):
            return False
    def forward(self):
        self.close_connection = True
        if self.headers.get("Host") != f"{bind}:{listen_port}" or not self.allowed():
            self.send_error(403); return
        req_origin = self.headers.get("Origin")
        if self.headers.get("Sec-Fetch-Site") == "cross-site" or req_origin not in (None, origin):
            self.send_error(403); return
        if not self.path.startswith("/") or self.path.startswith("//") or self.headers.get("Transfer-Encoding"):
            self.send_error(400); return
        if self.path in ("/mobile", "/mobile/") and self.command in ("GET","HEAD"):
            self.send_response(200)
            self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Content-Security-Policy",mobile_csp)
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(mobile)))
            self.send_header("Connection","close")
            self.end_headers()
            if self.command=="GET": self.wfile.write(mobile)
            return
        lens = self.headers.get_all("Content-Length") or []
        try:
            n = int(lens[0]) if len(lens) == 1 else 0
        except ValueError:
            self.send_error(400); return
        if n < 0 or n > (16 << 20) or len(lens) > 1:
            self.send_error(413); return
        if self.path=="/mobile/prefix-session":
            if not leases or self.command!="POST" or req_origin!=origin or n:
                self.send_error(403); return
            body=json.dumps({"lease":leases.issue(self.client_address[0])}).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Connection","close")
            self.end_headers()
            self.wfile.write(body); return
        body=self.rfile.read(n) if n else None
        hdr = {k:v for k,v in self.headers.items() if k.lower() not in hop|{"origin","referer","accept-encoding",_LEASE,_PROOF}
               and not k.lower().startswith(("x-forwarded-","tailscale-"))}
        if leases and req_origin==origin and self.command=="POST":
            requested=self.headers.get_all(_LEASE) or []
            if len(requested)==1:
                proof=leases.proof(requested[0],self.client_address[0],self.path,body or b"")
                if proof:
                    hdr[_PROOF]=proof
        if req_origin:
            hdr["Origin"] = upstream_origin
        c = http.client.HTTPConnection("127.0.0.1", upstream_port, timeout=300)
        sent = False
        try:
            c.request(self.command, self.path, body=body,
                      headers={**hdr,"Host":f"127.0.0.1:{upstream_port}","Connection":"close"})
            r = c.getresponse()
            self.send_response_only(r.status)
            for k,v in r.getheaders():
                if k.lower() in hop: continue
                if k.lower() == "location" and v.startswith(upstream_origin):
                    v = origin + v[len(upstream_origin):]
                self.send_header(k,v)
            streaming = (self.command != "HEAD" and self.request_version == "HTTP/1.1" and
                         r.getheader("Content-Type","").lower().startswith("text/event-stream") and
                         r.getheader("Content-Length") is None)
            if streaming:
                self.send_header("Transfer-Encoding","chunked")
            self.send_header("Connection","close")
            self.end_headers(); sent = True
            if self.command != "HEAD":
                self.connection.settimeout(300)
                while True:
                    chunk = r.read1(32768)
                    if not chunk: break
                    if streaming:
                        self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii")+chunk+b"\r\n")
                    else: self.wfile.write(chunk)
                    self.wfile.flush()
                if streaming:
                    self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
        except (OSError, http.client.HTTPException):
            if not sent:
                try: self.send_error(502)
                except OSError: pass
        finally:
            c.close()
    do_GET = do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = forward

class Server(ThreadingHTTPServer):
    daemon_threads=True

if __name__=="__main__":
    Server((bind,listen_port), Proxy).serve_forever()
