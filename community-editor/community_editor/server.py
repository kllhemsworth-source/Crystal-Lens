"""Single-user, localhost-only HTTP interface."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import secrets
from .engine import Editor

def make_server(port=8765,editor=None):
    editor=editor or Editor()
    secret=secrets.token_urlsafe(32)
    page=Path(__file__).with_name("static").joinpath("index.html").read_text()
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data,content_type="application/json"):
            raw=(json.dumps(data,allow_nan=False,ensure_ascii=False) if content_type=="application/json" else data).encode("utf-8")
            self.send_response(status); self.send_header("Content-Type",content_type+"; charset=utf-8")
            self.send_header("Content-Length",str(len(raw))); self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff"); self.send_header("X-Frame-Options","DENY")
            self.end_headers(); self.wfile.write(raw)
        def valid_host(self):
            return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")
        def do_GET(self):
            if not self.valid_host(): return self.reply(403,{"error":"Localhost only."})
            if self.path=="/": return self.reply(200,page.replace("__SESSION_TOKEN__",secret),"text/html")
            if self.path=="/api/status": return self.reply(200,editor.status())
            return self.reply(404,{"error":"Not found."})
        def do_POST(self):
            if not self.valid_host() or not secrets.compare_digest(self.headers.get("X-Editor-Token",""),secret):
                return self.reply(403,{"error":"Invalid local editor session."})
            try:
                length=int(self.headers.get("Content-Length","0"))
                if not 0<length<=128_000: raise ValueError("Request too large or empty.")
                data=json.loads(self.rfile.read(length))
                if not isinstance(data,dict): raise ValueError("Expected JSON object.")
                if self.path=="/api/load": result=editor.load(data["kind"],data.get("path",""),data.get("device","cpu"))
                elif self.path=="/api/cell": result=editor.matrix(data["name"],data["row"],data["col"])
                elif self.path=="/api/apply": result=editor.apply(data["name"],data["spec"])
                elif self.path=="/api/rollback": result=editor.rollback()
                elif self.path=="/api/compare": result=editor.compare(data["prompts"],data.get("max_tokens",8))
                else: return self.reply(404,{"error":"Not found."})
                self.reply(200,result)
            except (ValueError,KeyError,TypeError,IndexError,OverflowError) as exc:
                self.reply(400,{"error":str(exc)})
            except Exception as exc:
                self.reply(500,{"error":f"{type(exc).__name__}: {exc}"})
    return HTTPServer(("127.0.0.1",port),Handler)

def main():
    parser=argparse.ArgumentParser(description="Crystal Lens Community Editor — private localhost session")
    parser.add_argument("--port",type=int,default=8765)
    args=parser.parse_args()
    server=make_server(args.port)
    print(f"Crystal Lens: http://127.0.0.1:{server.server_port}",flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
if __name__=="__main__": main()
