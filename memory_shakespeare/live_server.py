# -*- coding: utf-8 -*-
"""Live dashboard for the enwik8 seed runs: per-step training loss + validation curves.

Run:  python live_server.py        (opens http://127.0.0.1:8765)
Data: runs/live_train.csv (snapshot of the running seeds' step logs)
      runs/<name>/metrics.jsonl (validation points)
      runs/<name>/train_log.csv (per-step log, written by future train.py runs)
"""

import csv
import json
import os
import re
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "runs")
PORT = int(os.environ.get("LIVE_PORT", "8765"))

VAL_RUNS = {
    "memory": ["enwik8_memory_n14_m175", "enwik8_memory_s1338",
               "enwik8_memory_s1339", "enwik8_memory_s1340"],
    "ffn": ["enwik8_ffn_d196_h80", "enwik8_ffn_s1338",
            "enwik8_ffn_s1339", "enwik8_ffn_s1340"],
    "latent": ["enwik8_memory_latent4", "enwik8_memory_latent4_s1338",
               "enwik8_memory_latent4_s1339", "enwik8_memory_latent4_s1340"],
}

PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>enwik8 live loss</title>
<style>
  html,body{margin:0;background:#11151c;color:#d7dde6;font:13px/1.4 Segoe UI,system-ui,sans-serif}
  .wrap{padding:10px 14px}
  h1{font-size:15px;font-weight:600;margin:2px 0 8px}
  .row{display:flex;gap:14px;flex-wrap:wrap}
  .card{background:#171d26;border:1px solid #232c38;border-radius:8px;padding:8px 10px}
  .card h2{font-size:12px;font-weight:600;margin:0 0 4px;color:#9fb0c4}
  canvas{width:100%;height:330px;display:block}
  .wide{flex:1 1 620px}
  #status{color:#7f8ea3;font-size:11px;margin-top:6px}
  .legend{font-size:11px;color:#9fb0c4;margin-top:2px}
</style></head>
<body><div class="wrap">
<h1>enwik8 &mdash; live loss</h1>
<div class="row">
  <div class="card wide"><h2>training loss (per step, rolling mean 20)</h2><canvas id="cTrain"></canvas></div>
  <div class="card wide"><h2>validation loss</h2><canvas id="cVal"></canvas></div>
</div>
<div id="status">loading...</div>
</div>
<script>
const COLORS = {memory:"#e05252", ffn:"#e8a33d", latent:"#3fbf6f"};
const TRAIN_COLORS = {1338:"#4ea1f7", 1339:"#3fbf6f", 1340:"#e05252"};

function rolling(points, win){
  if(points.length < win) win = Math.max(1, Math.floor(points.length/3));
  const out = [];
  let sum = 0;
  for(let i=0;i<points.length;i++){
    sum += points[i][1];
    if(i >= win) sum -= points[i-win][1];
    if(i >= win-1) out.push([points[i][0], sum/win]);
  }
  return out;
}

function draw(id, series, opts){
  const c = document.getElementById(id);
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth || 600, h = c.clientHeight || 330;
  c.width = w*dpr; c.height = h*dpr;
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,w,h);
  const m = {l:52,r:14,t:12,b:30};
  const W = w-m.l-m.r, H = h-m.t-m.b;
  let xs=[], ys=[];
  series.forEach(s => s.points.forEach(p => { xs.push(p[0]); ys.push(p[1]); }));
  if(!xs.length){ ctx.fillStyle="#5b6a7d"; ctx.fillText("no data yet", m.l, 40); return; }
  let x0=Math.min(...xs), x1=Math.max(...xs);
  let y0=Math.min(...ys), y1=Math.max(...ys);
  if(opts && opts.ylim){ y0=opts.ylim[0]; y1=opts.ylim[1]; }
  const pad=(y1-y0)*0.08; y0-=pad; y1+=pad;
  if(x1===x0) x1=x0+1;
  const X = v => m.l + (v-x0)/(x1-x0)*W;
  const Y = v => m.t + H - (v-y0)/(y1-y0)*H;
  ctx.strokeStyle="#243040"; ctx.fillStyle="#7f8ea3"; ctx.lineWidth=1;
  ctx.font="11px Segoe UI";
  for(let i=0;i<=4;i++){
    const v = y0 + (y1-y0)*i/4;
    ctx.beginPath(); ctx.moveTo(m.l, Y(v)); ctx.lineTo(m.l+W, Y(v)); ctx.stroke();
    ctx.fillText(v.toFixed(3), 8, Y(v)+3);
  }
  for(let i=0;i<=5;i++){
    const v = x0 + (x1-x0)*i/5;
    ctx.beginPath(); ctx.moveTo(X(v), m.t); ctx.lineTo(X(v), m.t+H); ctx.stroke();
    ctx.fillText(Math.round(v), X(v)-10, m.t+H+16);
  }
  series.forEach(s => {
    if(!s.points.length) return;
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 1.6; ctx.globalAlpha = s.alpha || 1;
    ctx.beginPath();
    s.points.forEach((p,i) => i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])));
    ctx.stroke(); ctx.globalAlpha = 1;
  });
  let lx = m.l + 8, ly = m.t + 2;
  ctx.font="11px Segoe UI";
  series.forEach(s => {
    if(!s.points.length || s.legend === false) return;
    ctx.fillStyle = s.color; ctx.fillRect(lx, ly+2, 9, 3);
    ctx.fillStyle = "#9fb0c4"; ctx.fillText(s.name, lx+14, ly+7);
    lx += ctx.measureText(s.name).width + 34;
  });
}

let state = {train:{}, val:{}, updated:""};

function render(){
  const trainSeries = Object.keys(state.train).sort().map(seed => ({
    name: "latent seed " + seed, color: TRAIN_COLORS[seed] || "#888",
    points: rolling(state.train[seed], 20)
  }));
  draw("cTrain", trainSeries, {ylim:[1.8, 4.6]});

  const valSeries = [];
  Object.keys(state.val).forEach(family => {
    state.val[family].forEach((run, i) => valSeries.push({
      name: run.name, color: COLORS[family] || "#888",
      alpha: i === 0 ? 1.0 : 0.45, width: i === 0 ? 2 : 1.2,
      legend: i === 0,
      points: run.points.filter(p => p[0] >= 200)
    }));
  });
  draw("cVal", valSeries, {ylim:[1.9, 2.8]});
}

async function refresh(){
  try{
    const r = await fetch("/data", {cache:"no-store"});
    state = await r.json();
    render();
    const steps = Object.keys(state.train).sort().map(s => {
      const p = state.train[s]; return s + ":" + (p.length ? p[p.length-1][0] : "-");
    }).join("  ");
    document.getElementById("status").textContent =
      "updated " + state.updated + "   |   steps  " + steps +
      "   |   val runs " + Object.values(state.val).reduce((a,b)=>a+b.length,0);
  }catch(e){
    document.getElementById("status").textContent = "fetch failed: " + e;
  }
}
setInterval(refresh, 2000);
refresh();
window.addEventListener("resize", render);
</script></body></html>
"""


def _read_train():
    out = {}
    snap = os.path.join(RUNS, "live_train.csv")
    if os.path.exists(snap):
        with open(snap, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out.setdefault(row["seed"], []).append([int(row["step"]), float(row["train_loss"])])
    for name in sorted(os.listdir(RUNS)):
        console_path = os.path.join(RUNS, name, "console.log")
        if name not in out and os.path.exists(console_path):
            pts = []
            with open(console_path, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    m = re.match(r"s*steps+(d+)s+|s+losss+([0-9.]+)", line)
                    if m:
                        pts.append([int(m.group(1)), float(m.group(2))])
            if pts:
                out[name] = pts
        path = os.path.join(RUNS, name, "train_log.csv")
        if not os.path.exists(path) or name in out:
            continue
        pts = []
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    pts.append([int(row["step"]), float(row["loss"])])
                except (KeyError, ValueError):
                    pass
        if pts:
            out[name] = pts
    for seed in list(out):
        out[seed].sort(key=lambda p: p[0])
    return out


def _read_val():
    out = {}
    for family, names in VAL_RUNS.items():
        runs = []
        for name in names:
            path = os.path.join(RUNS, name, "metrics.jsonl")
            if not os.path.exists(path):
                continue
            pts = []
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    pts.append([rec["step"], rec["val_loss"]])
            if pts:
                runs.append({"name": name.replace("enwik8_", ""), "points": pts})
        out[family] = runs
    return out


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/data"):
            body = json.dumps({
                "updated": datetime.now().strftime("%H:%M:%S"),
                "train": _read_train(),
                "val": _read_val(),
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print("serving on http://127.0.0.1:%d" % PORT)
    server.serve_forever()


if __name__ == "__main__":
    main()
