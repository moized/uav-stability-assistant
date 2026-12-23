"""The assistant as a page in your browser, made for a demonstration: three tabs, and examples that need no typing.

  Check and correct my drawing    a drawing and its parts list in; the static margin and the corrected aircraft out
  Draw from words                 a sentence in; a UAV out
  How it works                    the model and its measured errors

  python -m iha.studio            opens http://127.0.0.1:8750 (this computer only; nothing is sent anywhere)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import tempfile
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES, FIGURE = ROOT / "examples", ROOT / "report/figures/two_tower.png"
LIMIT = 20_000_000                                                             # bytes of one request
WORDS = ["Draw a UAV with a long slender wing and a T-tail. Wing 400 g, fuselage 700 g, tail 60 g, battery 500 g, motor 150 g. Static margin 10 %.",
         "Kısa geniş kanatlı bir İHA çiz. Kanat 600 g, gövde 500 g, kuyruk 90 g, pil 450 g, motor 120 g. Marj %12 olsun.",
         "Wing 400 g, fuselage 700 g, battery 500 g, tail 200 g. Generate the UAV with around 10 % margin.",
         "Draw a flying wing without a tail. Wing 900 g, battery 500 g, motor 150 g. Static margin 8 %."]
# name, folder, whether the nose is hidden
DRAWINGS = [("A test aircraft, drawn by hand", "", False), ("One that the battery alone cannot save", "nofit", False),
            ("A real aircraft: BRICK of UNSW, with its team's list", "real", False), ("A failure: the nose is hidden", "", True)]
# median error of the static margin, % of the mean chord, means of three seeds: familiar shapes, new shapes (the README's table)
ERRORS = [("This model: drawing and list", "1.9", "3.2"), ("CLIP, the drawing alone", "3.5", "6.1"), ("U-Net in its place", "2.8", "5.7"), ("CLIP end to end, no physics", "4.5", "12.2"),
          ("This model without the list", "22.9", "44.2"), ("This model without the drawing", "20.2", "30.3")]

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>UAV stability assistant</title><style>
:root{--ink:#191919;--muted:#5f6368;--line:#dcdfe4;--blue:#1f6fd1;--soft:#f3f6fa}
*{box-sizing:border-box}body{margin:0;font:16px/1.5 "DejaVu Sans",Verdana,system-ui,sans-serif;color:var(--ink);background:#fff}
header{padding:16px 28px;border-bottom:1px solid var(--line);display:flex;gap:32px;align-items:baseline;flex-wrap:wrap}
h1{font-size:19px;margin:0}h2{font-size:22px;line-height:1.3;margin:0 0 6px}nav button{all:unset;cursor:pointer;padding:4px 0;margin-right:24px;color:var(--muted);border-bottom:2px solid transparent}
nav button:focus-visible{outline:2px solid var(--blue);outline-offset:4px}nav button.on{color:var(--ink);border-color:var(--blue)}
main{display:grid;grid-template-columns:minmax(300px,400px) 1fr;min-height:calc(100vh - 64px)}
form{padding:20px 28px;border-right:1px solid var(--line)}label,.label{display:block;font-weight:700;margin:0 0 6px}
textarea{width:100%;min-height:150px;padding:10px;border:1px solid var(--line);border-radius:6px;font:inherit;font-size:15px;resize:vertical}
input[type=text]{width:100%;padding:10px;border:1px solid var(--line);border-radius:6px;font:inherit;font-size:15px;margin-bottom:4px}#l{margin-bottom:14px}
textarea:focus,input[type=text]:focus,.drop:focus-within{outline:2px solid var(--blue);outline-offset:1px}
.ex{all:unset;display:block;cursor:pointer;color:var(--blue);font-size:14px;line-height:1.4;margin:9px 0}.ex:hover{text-decoration:underline}.ex:focus-visible{outline:2px solid var(--blue)}
.go{font:inherit;font-weight:700;color:#fff;background:var(--blue);border:0;border-radius:6px;padding:10px 20px;margin:14px 8px 0 0;cursor:pointer}.go.second{color:var(--ink);background:var(--soft);font-weight:400}
.go:disabled{opacity:.5;cursor:wait}.drop{border:1px dashed #aab0b8;border-radius:6px;padding:12px;margin-bottom:16px;text-align:center;color:var(--muted);font-size:14px}
.drop input{position:absolute;opacity:0;width:1px;height:1px}.pick{display:inline;color:var(--blue);font-weight:400;cursor:pointer;text-decoration:underline}.drop img{display:block;max-width:100%;max-height:190px;margin:0 auto 8px}
.out{padding:20px 28px}.out img{width:100%;max-width:1400px;display:block}.out img.small{max-width:760px}#say{margin:0 0 14px;max-width:110ch}.hint{color:var(--muted);font-size:14px}.examples{margin:18px 0 0}[hidden]{display:none!important}
#how{padding:22px 28px;display:grid;grid-template-columns:minmax(0,1.25fr) minmax(320px,1fr);gap:36px;align-items:start;max-width:1700px}#how img{width:100%;display:block}
table{border-collapse:collapse;width:100%;margin:0 0 18px;font-size:15px}td,th{padding:7px 8px;border-bottom:1px solid var(--line);text-align:right}td:first-child,th:first-child{text-align:left;padding-left:0}th{font-weight:400;color:var(--muted);font-size:14px}tr.us td{font-weight:700}
@media(max-width:900px){main,#how{grid-template-columns:1fr}form{border-right:0;border-bottom:1px solid var(--line)}}
</style></head><body><header><h1>UAV stability assistant</h1><nav><button id="t0" class="on">Check and correct my drawing</button><button id="t1">Draw from words</button><button id="t2">How it works</button></nav></header><main id="work">
<form id="f0"><div class="label">Top view, nose up</div><div class="drop" id="drop"><img id="thumb" alt="your drawing" hidden><input id="p" type="file" accept="image/*"><label for="p" class="pick">Choose a picture</label> or drop it here</div>
<label for="l">Parts list</label><textarea id="l" placeholder="Wingspan 180 cm. Wing 450 g, fuselage 600 g, horizontal tail 60 g, fin 40 g, battery 500 g at 30 cm from the nose, motor 120 g at 3 cm from the nose."></textarea>
<label for="v">Change something? (optional)</label><input id="v" type="text" placeholder="a T-tail and a long slender wing">
<button class="go" type="submit">Check</button><div class="examples"><div class="hint">Examples:</div><div id="dr"></div></div></form>
<form id="f1" hidden><label for="w">What should the UAV be like?</label><textarea id="w" placeholder="Masses, a wingspan, words about the shape, the static margin. English or Turkish."></textarea>
<button class="go" type="submit">Draw</button><button class="go second" type="button" id="again">Another one</button><div class="examples"><div class="hint">Examples:</div><div id="ex"></div></div></form>
<section class="out" aria-live="polite"><h2 id="head"></h2><p id="say">Choose an example, or bring your own drawing and list.</p><img id="pic" alt="" hidden></section></main>
<section id="how" hidden><img src="/figure" alt="The model: CLIP's image tower sees the drawing, its text tower reads the list; both are matched and checked, and physics computes the static margin">
<div><h2>Median error of the static margin</h2><p class="hint">% of the mean chord; means of three training seeds</p><table><tr><th></th><th>familiar shapes</th><th>new shapes</th></tr>__ERRORS__</table>
<h2>Drawing from words</h2><p>The same text tower, now frozen, reads a sentence. A small network turns it into 48 drafts of an aircraft. Physics drops those that do not suit the masses and puts the battery where the margin is right. Then the model reads the finished drawing back.</p>
<h2>Limits</h2><p>Trained on synthetic aircraft with a wing and a tail behind it. It refuses most technical drawings of real aircraft and asks for a few numbers instead. A design aid, not a clearance to fly.</p></div></section><script>
const $=q=>document.getElementById(q);let seed=0,data=null,last=['',''],busy=false;const EX=__EXAMPLES__,DR=__DRAWINGS__;
const item=(box,t,f)=>{const b=document.createElement('button');b.type='button';b.className='ex';b.textContent=t;b.onclick=f;$(box).append(b)};
EX.forEach(t=>item('ex',t,()=>{$('w').value=t;seed=0;draw()}));
DR.forEach((t,i)=>item('dr',(i+1)+'. '+t,async()=>{const d=await(await fetch('/example/'+i)).json();data=d.image;$('thumb').src=data;$('thumb').hidden=false;$('l').value=d.text;$('v').value='';put('','Press Check.')}));
const put=(h,t,p,small)=>{$('head').textContent=h;$('say').textContent=t;$('pic').hidden=!p;$('pic').className=small?'small':'';if(p){$('pic').src=p;$('pic').alt=h}};
const show=m=>{[0,1,2].forEach(i=>$('t'+i).className=i==m?'on':'');$('work').hidden=m==2;$('how').hidden=m!=2;$('f0').hidden=m!=0;$('f1').hidden=m!=1;if(m<2&&!busy)put('',m?'Write a sentence, or choose an example.':'Choose an example, or bring your own drawing and list.')};
[0,1,2].forEach(i=>$('t'+i).onclick=()=>show(i));
async function ask(path,body){const b=document.querySelectorAll('.go,.ex');b.forEach(x=>x.disabled=true);busy=true;const t=Date.now();put('Working ...','0 s');
 const tick=setInterval(()=>$('say').textContent=Math.round((Date.now()-t)/1000)+' s',500);
 try{const d=await(await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();clearInterval(tick);put(d.title||'',d.message,d.picture,d.small)}
 catch(e){clearInterval(tick);put('No answer','Is the program still running in the terminal?')}
 busy=false;b.forEach(x=>x.disabled=false)}
const draw=()=>{if($('w').value.trim())ask('/draw',{text:$('w').value,seed})};$('f1').onsubmit=e=>{e.preventDefault();seed=0;draw()};$('again').onclick=()=>{seed++;draw()};
const take=f=>{const r=new FileReader();r.onload=()=>{data=r.result;$('thumb').src=data;$('thumb').hidden=false};r.readAsDataURL(f)};$('p').onchange=e=>e.target.files[0]&&take(e.target.files[0]);
$('drop').ondragover=e=>e.preventDefault();$('drop').ondrop=e=>{e.preventDefault();e.dataTransfer.files[0]&&take(e.dataTransfer.files[0])};
$('f0').onsubmit=e=>{e.preventDefault();ask('/check',{image:data,text:$('l').value,wish:$('v').value})};
</script></body></html>"""


def as_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


class Assistant:
    """Both directions behind one lock: one request at a time."""

    def __init__(self, drawer: Path, reader: Path):
        from iha.draw.design import Designer
        self.lock, self.des = threading.Lock(), Designer(drawer, reader)

    def draw(self, q: dict) -> dict:
        from iha.draw.design import save, summary
        d = self.des(str(q["text"])[:4000], seed=int(q.get("seed", 0)))
        back = (d.get("answer") or {}).get("static_margin")
        title = f"Static margin {100 * d['margin']:.0f} % by physics" + (f"; the model reads {100 * back:.0f} % from the finished drawing" if back is not None else "")
        with tempfile.TemporaryDirectory() as t:
            return {"title": title, "message": summary(d), "picture": as_url(save(d, Path(t)).read_bytes())}

    def check(self, q: dict) -> dict:
        from PIL import Image, UnidentifiedImageError

        from iha.draw.correct import advice, correct, save
        from iha.assistant import PLAUSIBLE_SM, assess, draw_answer
        eye, text, im = (self.des.eye, self.des.gate), str(q.get("text") or "")[:8000], None
        if q.get("image"):
            try:
                im = Image.open(io.BytesIO(base64.b64decode(q["image"].split(",", 1)[1])))
                im.load()
            except (UnidentifiedImageError, OSError, ValueError, IndexError):
                return {"title": "This file could not be opened as a picture", "message": "Please send a PNG or JPG: one aircraft from above, nose up."}
        if im is None or not text.strip():
            return {"title": "", "message": assess(im, text or None, reader=eye[0], gate=eye[1])["message"]}
        wish = str(q.get("wish") or "").strip()[:500]
        if wish:
            from iha.draw.edit import edit, words
        d = edit(im, text, wish, self.des) if wish else correct(im, text, *eye)
        with tempfile.TemporaryDirectory() as t:
            if not d["ok"]:                                                    # no corrected drawing: the answer, with the planform as read when there is one
                r = d["answer"]
                if not r.get("ok"):
                    return {"title": "No answer", "message": d["message"]}
                odd = not PLAUSIBLE_SM[0] <= r["static_margin"] <= PLAUSIBLE_SM[1]
                return {"title": f"Static margin {100 * r['static_margin']:.0f} %: no sensible aircraft has this" if odd else state(r),
                        "message": "Something is wrong with the input. Is the whole aircraft in the drawing, nose included, and are the positions in the list right? Below: the shape as the model read it." if odd else d["message"],
                        "picture": as_url(draw_answer(r, Path(t) / "a.png").read_bytes()), "small": True}
            r = d["answer"]
            more = " Check the input: " + "; ".join(r["conflicts"]) + "." if r["conflicts"] else ""
            return {"title": words(d) if wish else state(r), "message": advice(d, now=bool(wish)) + more, "picture": as_url(save(d, Path(t)).read_bytes())}


def state(r: dict) -> str:
    sm = 100 * r["static_margin"]
    return f"Static margin {sm:.0f} %: " + ("unstable" if sm <= 0 else "stable, inside the 5-25 % band" if r["in_band"] else "stable, but below the 5-25 % band" if sm < 5 else "stable, but above the 5-25 % band")


def example(i: int) -> dict:
    """The drawing and the list of one entry of DRAWINGS."""
    _, folder, hidden = DRAWINGS[i]
    f = EXAMPLES / folder
    im = (f / "uav_sketch.png").read_bytes()
    if hidden:
        from PIL import Image

        from iha.demo import hide_nose
        out = io.BytesIO()
        hide_nose(Image.open(io.BytesIO(im))).save(out, "PNG")
        im = out.getvalue()
    return {"image": as_url(im), "text": (f / "uav_text.txt").read_text(encoding="utf-8").strip()}


def handler(app: Assistant):
    class Handler(BaseHTTPRequestHandler):
        def send(self, body: bytes, kind: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                rows = "".join(f"<tr{' class=us' if k == 0 else ''}><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for k, (a, b, c) in enumerate(ERRORS))
                page = PAGE.replace("__EXAMPLES__", json.dumps(WORDS)).replace("__DRAWINGS__", json.dumps([d[0] for d in DRAWINGS])).replace("__ERRORS__", rows)
                self.send(page.encode(), "text/html; charset=utf-8")
            elif self.path in [f"/example/{i}" for i in range(len(DRAWINGS))]:
                self.send(json.dumps(example(int(self.path[-1]))).encode(), "application/json")
            elif self.path == "/figure" and FIGURE.is_file():
                self.send(FIGURE.read_bytes(), "image/png")
            else:
                self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            job = {"/draw": app.draw, "/check": app.check}.get(self.path)
            if job is None or n > LIMIT:
                return self.send(b"{}", "application/json", 404 if job is None else 413)
            t = time.time()
            try:
                q = json.loads(self.rfile.read(n))
                with app.lock:
                    out = job(q)
            except Exception:
                traceback.print_exc()
                out = {"title": "That could not be worked out", "message": "The terminal shows why."}
            print(f"{self.path} {time.time() - t:.1f} s", flush=True)
            self.send(json.dumps(out).encode(), "application/json")

        def log_message(self, *a):
            pass
    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8750)
    ap.add_argument("--no-browser", action="store_true")
    from iha.draw.design import WEIGHTS
    ap.add_argument("--drawer", type=Path, default=WEIGHTS / "drawer.pt")
    ap.add_argument("--reader", type=Path, default=WEIGHTS / "drawer_reader.pt")
    a = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(Assistant(a.drawer, a.reader)))
    print(f"http://127.0.0.1:{a.port}  (Ctrl+C stops it)", flush=True)
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, [f"http://127.0.0.1:{a.port}"]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
