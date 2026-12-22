"""Live pictures of both robot cameras on this PC (colour above, depth below), while the Jetson records.

    python live_view.py            then open http://127.0.0.1:8093

The recorder (depth_record.py, runs while the policy runs) hands out its newest pictures on the Jetson's own loopback
port 5612; this program fetches them through ssh (key login, `ssh -W`) and serves one page to this PC only.
It keeps trying, so it can stay open while the robot is stopped, restarted or unplugged. Stop: Ctrl-C.
"""
import http.server, json, subprocess, sys, threading, time, urllib.parse

HOST, KEY, PORT, JPORT = "192.168.1.20", "192.168.1.20", 8093, 5612    # example: address of your Jetson
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=yes", "-o", "HostKeyAlias=" + KEY,
       "-o", "ServerAliveInterval=2", "-o", "ServerAliveCountMax=3", "-W", "127.0.0.1:%d" % JPORT, "-l", "user", HOST]
cond, state = threading.Condition(), {"link": "off", "cam": {}, "n": 0}


def read_stream(f):
    """Pictures of one connection until it ends."""
    def exact(n):
        b = f.read(n)
        if len(b) < n:
            raise EOFError
        return b
    while True:
        h = f.readline()
        if not h:
            return
        with cond:
            state["link"] = "on"
        w = h.decode("ascii").split()
        if len(w) != 6:
            continue
        rgb, view = exact(int(w[2])), exact(int(w[3]))
        now = time.monotonic()
        with cond:
            c = state["cam"].setdefault(w[0], {"times": [], "gaps": 0, "t": now})
            if now - c["t"] > 1.0:
                c["gaps"] += 1
            state["n"] += 1
            c.update(rgb=rgb, view=view, t=now, n=state["n"], near=float(w[4]), far=float(w[5]))
            c["times"] = [x for x in c["times"] if now - x < 2.0] + [now]
            cond.notify_all()


def fetch():
    while True:
        p = subprocess.Popen(SSH, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        err = []
        threading.Thread(target=lambda q=p: err.extend(q.stderr.read().decode("utf-8", "replace").splitlines()), daemon=True).start()
        try:
            read_stream(p.stdout)
        except (EOFError, ValueError, OSError):
            pass
        try:                                   # Windows refuses the kill when ssh is just ending by itself
            p.kill()
        except OSError:
            pass
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            pass
        time.sleep(0.2)
        no_rec = any("open failed" in x or "refused" in x and "channel" in x for x in err)
        with cond:
            state["link"] = "no recording" if no_rec else "off"
        time.sleep(1.0)


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>천둥 카메라</title><style>
body{margin:0;background:#111;color:#eee;font:15px 'Malgun Gothic',sans-serif}#g{display:flex;gap:12px;padding:10px;justify-content:center}
.c{min-width:0}#d415{flex:0 1 min(56vw,54vh)}#d405{flex:0 1 min(32vw,30.4vh)}#d405 .b{aspect-ratio:3/4}h2{font-size:16px;margin:0 0 6px;display:flex;justify-content:space-between;flex-wrap:wrap}.ok{color:#7d7}.bad{color:#f66;font-weight:700}
.b{position:relative;background:#000;margin-bottom:8px;aspect-ratio:4/3}canvas{width:100%;height:100%;display:block;object-fit:contain}
.dead canvas{opacity:.25}#s{padding:8px 14px;background:#222}.l{display:flex;align-items:center;gap:8px;font-size:13px}
.l i{flex:1;height:10px;background:linear-gradient(90deg,#c22,#f93,#ee4,#4d6,#3bd,#44c)}</style>
<div id="s">연결 중</div><div id="g"></div><script>
const CAM=[['d415','D415 (앞쪽)',0],['d405','D405 (아래쪽)',1]],g=document.getElementById('g'),last={};
const ST=[[204,34,34],[255,153,51],[238,238,68],[68,221,102],[51,187,221],[68,68,204]],LUT=[];
for(let v=0;v<256;v++){const x=Math.min(1,Math.max(0,(v-55)/200))*5,i=Math.min(4,x|0),f=x-i;LUT.push(v<30?[0,0,0]:ST[i].map((a,k)=>a+(ST[i+1][k]-a)*f));}
for(const [k,t] of CAM)g.insertAdjacentHTML('beforeend',`<div class="c" id="${k}"><h2><span>${t}</span><span class="st"></span></h2><div class="b"><canvas class="rgb"></canvas></div><div class="b"><canvas class="view"></canvas></div><div class="l"><span class="near"></span><i></i><span class="far"></span></div></div>`);
async function draw(k,kind,n,rot){const r=await fetch(`/pic?cam=${k}&kind=${kind}&n=${n}`);if(!r.ok)return;const b=await createImageBitmap(await r.blob()),c=document.querySelector(`#${k} .${kind}`),w=b.width,h=b.height;
 const o=new OffscreenCanvas(w,h),x=o.getContext('2d',{willReadFrequently:true});x.drawImage(b,0,0);
 if(kind==='view'){const d=x.getImageData(0,0,w,h),p=d.data;for(let i=0;i<p.length;i+=4){const q=LUT[p[i]];p[i]=q[0];p[i+1]=q[1];p[i+2]=q[2];}x.putImageData(d,0,0);}
 c.width=rot?h:w;c.height=rot?w:h;const y=c.getContext('2d');if(rot){y.translate(h,0);y.rotate(Math.PI/2);}y.drawImage(o,0,0);}
async function loop(){let n=0;for(;;){try{const s=await(await fetch('/state?n='+n)).json();n=s.n;
 document.getElementById('s').textContent={on:'로봇 카메라 실시간 화면',off:'로봇에 연결되지 않았습니다. 다시 연결하는 중입니다.','no recording':'카메라가 꺼져 있습니다. 로봇이 정책으로 움직이는 동안만 나옵니다.'}[s.link];
 await Promise.all(CAM.map(async([k,,rot])=>{const c=s.cam[k],e=document.getElementById(k),q=e.querySelector('.st'),live=c&&s.link==='on'&&c.age<1;
  e.classList.toggle('dead',!live);q.className='st '+(live?'ok':'bad');q.textContent=!c?'영상 없음':(live?`초당 ${c.fps}장`:`끊김 ${c.age.toFixed(0)}초`)+(c.gaps?` · 끊긴 횟수 ${c.gaps}`:'');
  if(!c)return;e.querySelector('.near').textContent=c.near+' m';e.querySelector('.far').textContent=c.far+' m';
  if(last[k]!==c.n){last[k]=c.n;await Promise.all([draw(k,'rgb',c.n,rot),draw(k,'view',c.n,rot)]);}}));
 }catch(e){document.getElementById('s').textContent='이 컴퓨터의 화면 프로그램이 꺼졌습니다.';await new Promise(r=>setTimeout(r,1000));}}}
loop();</script></html>"""


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send(self, code, kind, b):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.headers.get("Host", "") not in ("127.0.0.1:%d" % PORT, "localhost:%d" % PORT):       # this PC's own pages only
            return self.send(403, "text/plain", b"")
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))
        if u.path == "/":
            return self.send(200, "text/html; charset=utf-8", PAGE.encode())
        if u.path == "/state":
            with cond:
                cond.wait_for(lambda: state["n"] > int(q.get("n", 0)), 0.5)
                now = time.monotonic()
                r = dict(link=state["link"], n=state["n"], cam={k: dict(n=c["n"], age=now - c["t"], near=c["near"], far=c["far"], gaps=c["gaps"],
                         fps=round(sum(now - x < 2.0 for x in c["times"]) / 2)) for k, c in state["cam"].items()})
            return self.send(200, "application/json", json.dumps(r).encode())
        if u.path == "/pic":
            with cond:
                b = state["cam"].get(q.get("cam"), {}).get("rgb" if q.get("kind") == "rgb" else "view")
            return self.send(200, "image/jpeg", b) if b else self.send(404, "text/plain", b"")
        self.send(404, "text/plain", b"")


if __name__ == "__main__":
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H)
    threading.Thread(target=fetch, daemon=True).start()
    print("open http://127.0.0.1:%d" % PORT, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
