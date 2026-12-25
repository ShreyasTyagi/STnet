#!/usr/bin/env python3
"""Per-frame analysis instrumentation.

Merges, for every saved frame: GAP8 STnet raw, STnet+KF, Server (full 160x160 and crop 160x96)
readings (+server KF), Wi-Fi/radio telemetry (ping etc.) into ONE table (`frame_table.csv`) and builds a
self-contained interactive viewer (`frame_explorer.html`) to step through frames and inspect every value.

Usage:
  python scripts/generate_frame_explorer.py --session-dir data/<session>/<clip> [--out-dir results/<session>]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

UNIFIED_PICK = [
    "srv_x", "srv_y", "srv_z", "srv_phi", "srv_detected", "score", "num_detections", "srv_infer_ms",
    "srv_kf_x", "srv_kf_y", "srv_kf_phi",
]
CROP_PICK = ["srv_x", "srv_y", "srv_phi", "srv_detected", "score", "srv_infer_ms"]


def _predict_dory_xy(dory_dir: Path, session_dir: Path, frame_files: pd.Series, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Run exact INT8 DORY inference on top-96 cropped frames matching GAP8."""
    import cv2
    import torch
    import torch.nn.functional as F
    from offload.models.dory_export import _load_hex_layers, parse_network_c_metadata
    from offload.models.stnet_backbone import preprocess_frame_for_gap8

    imgs = []
    for rel in frame_files:
        im = cv2.imread(str(session_dir / str(rel)), cv2.IMREAD_GRAYSCALE)
        if im is None:
            imgs.append(np.zeros((96, 160), dtype=np.uint8))
        else:
            proc = preprocess_frame_for_gap8(im, target_h=96, target_w=160)
            imgs.append(np.clip(np.rint(proc), 0.0, 255.0).astype(np.uint8))
    arr_u8 = np.stack(imgs, axis=0)

    eps, eff_mode = parse_network_c_metadata(dory_dir / "src/network.c")
    conv_layers, w8, b8 = _load_hex_layers(dory_dir)
    w_nchw = [
        torch.from_numpy(
            np.transpose(l["w_i32"].reshape(l["cout"], l["ksize"], l["ksize"], l["cin"]), (0, 3, 1, 2)).astype(np.float64)
        )
        for l in conv_layers
    ]
    k_list = [torch.from_numpy(l["k_i64"]).view(1, -1, 1, 1) for l in conv_layers]
    lam_list = [torch.from_numpy(l["lam_i64"]).view(1, -1, 1, 1) for l in conv_layers]

    n = len(arr_u8)
    px = np.empty(n, dtype=np.float64)
    py = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            x = torch.from_numpy(arr_u8[start:end].astype(np.float64)).unsqueeze(1)
            for idx, l in enumerate(conv_layers):
                phi = F.conv2d(x, w_nchw[idx], stride=l["stride"], padding=l["pad"]).to(torch.int64)
                y = torch.clamp((phi * k_list[idx] + lam_list[idx]) >> int(l["out_shift"]), 0, 255)
                if idx == 0:
                    y = F.max_pool2d(y.to(torch.float64), kernel_size=2, stride=2).to(torch.int64)
                x = y.to(torch.float64)
            in_flat = x.to(torch.int32).permute(0, 2, 3, 1).contiguous().view(end - start, 1920).numpy()
            out_i32 = (in_flat @ w8.T + b8[None, :]).astype(np.int32)
            raw_f32 = out_i32.astype(np.float64) * eps[None, :]
            px[start:end] = raw_f32[:, 0]
            if eff_mode in ("unorm", "unorm_sincos"):
                py[start:end] = -raw_f32[:, 1] * raw_f32[:, 0]
            else:
                py[start:end] = raw_f32[:, 1]
    return px, py


def build_frame_table(session_dir: Path, dory_dir: Path | None = None) -> pd.DataFrame:
    frames = pd.read_csv(session_dir / "frames.csv")
    out = frames.copy()
    out["t_s"] = out["host_rx_ts_s"] - float(out["host_rx_ts_s"].iloc[0])
    # STnet raw (aligned) = gap8_x/y/z/phi ; with Kalman = gap8_kf_*
    for tag, fname, pick in (("full", "unified_full_160x160.csv", UNIFIED_PICK),
                             ("crop", "unified_crop_160x96.csv", CROP_PICK)):
        p = session_dir / fname
        if not p.exists():
            continue
        u = pd.read_csv(p)[["seq"] + pick].copy()
        u = u.rename(columns={c: f"{tag}_{c}" for c in pick})
        out = out.merge(u, on="seq", how="left")

    # Optional New XY INT8 DORY model + Kalman Filter
    if dory_dir is not None and (dory_dir / "src/network.c").exists() and "frame_file" in out.columns:
        from offload.kalman import run_kf_on_series

        nx, ny = _predict_dory_xy(dory_dir, session_dir, out["frame_file"])
        out["new_xy_x"] = nx
        out["new_xy_y"] = ny
        kf = run_kf_on_series(timestamps_s=out["host_rx_ts_s"].to_numpy(dtype=float), xs=nx, ys=ny)
        out["new_xy_kf_x"] = kf["x"]
        out["new_xy_kf_y"] = kf["y"]
        out["new_xy_kf_vx"] = kf["vx"]
        out["new_xy_kf_vy"] = kf["vy"]

    # Differences Server(full) - STnet (and Server(full) - New XY)
    if "full_srv_x" in out.columns:
        det = out["full_srv_detected"] == 1
        out["diff_x_srv_minus_gap8"] = np.where(det, out["full_srv_x"] - out["gap8_x"], np.nan)
        out["diff_y_srv_minus_gap8"] = np.where(det, out["full_srv_y"] - out["gap8_y"], np.nan)
        out["diff_xy_srv_minus_gap8"] = np.hypot(out["diff_x_srv_minus_gap8"], out["diff_y_srv_minus_gap8"])
        dphi = out["full_srv_phi"] - out["gap8_phi"]
        out["diff_phi_deg_srv_minus_gap8"] = np.where(det, np.degrees(np.arctan2(np.sin(dphi), np.cos(dphi))), np.nan)
        out["diff_x_kf_minus_raw"] = out["gap8_kf_x"] - out["gap8_x"]
        out["diff_y_kf_minus_raw"] = out["gap8_kf_y"] - out["gap8_y"]
        if "new_xy_x" in out.columns:
            out["diff_x_srv_minus_new_xy"] = np.where(det, out["full_srv_x"] - out["new_xy_x"], np.nan)
            out["diff_y_srv_minus_new_xy"] = np.where(det, out["full_srv_y"] - out["new_xy_y"], np.nan)
            out["diff_xy_srv_minus_new_xy"] = np.hypot(out["diff_x_srv_minus_new_xy"], out["diff_y_srv_minus_new_xy"])
            out["diff_x_new_xy_kf_minus_raw"] = out["new_xy_kf_x"] - out["new_xy_x"]
            out["diff_y_new_xy_kf_minus_raw"] = out["new_xy_kf_y"] - out["new_xy_y"]
    return out


HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Frame Explorer __TITLE__</title>
<style>
body{margin:0;background:#0d1117;color:#e6edf3;font:12px monospace}
#top{display:flex;gap:12px;padding:8px}
#left{width:430px}
canvas{background:#000}
#img{width:420px;height:420px;border:1px solid #30363d}
.ctl{margin:6px 0}
button,select,input{background:#161b22;color:#e6edf3;border:1px solid #30363d;padding:3px 6px}
#charts{flex:1;display:flex;flex-direction:column;gap:4px}
.ch{height:130px;width:100%;border:1px solid #30363d}
table{border-collapse:collapse;width:100%}
td{padding:1px 6px;border-bottom:1px solid #21262d}
td.k{color:#8b949e}
.o{color:#ff9f43}.g{color:#7ee787}.c{color:#39d0ff}.m{color:#d2a8ff}.r{color:#ff7b72}.y{color:#facc15}.p{color:#f472b6}
#vals{height:300px;overflow:auto;border:1px solid #30363d;margin-top:6px}
.sec{background:#1c2128;color:#8b949e}
</style></head><body>
<div id="top"><div id="left">
<canvas id="img" width="420" height="420"></canvas>
<div class="ctl"><input id="sl" type="range" min="0" max="0" value="0" style="width:420px"></div>
<div class="ctl"><button id="prev">&lt; (A)</button><button id="next">(D) &gt;</button>
<button id="play">play</button> <label><input id="gain" type="checkbox" checked> auto linear gain (dark frames)</label>
<label><input id="fn" type="checkbox" checked> markers: ◯orange=Stock GAP8, ✚cyan=Server, ◆yellow=NewXY, ●pink=NewXY+KF</label></div>
<div class="ctl">go to seq <input id="goto" size=6> <button id="gob">go</button>
jump: <button id="bigd">biggest |Δxy|</button><button id="nxd">next big diff</button><button id="nxm">next server miss</button><button id="nxp">next ping spike</button></div>
<div id="vals"></div></div>
<div id="charts"></div></div>
<script>
const D=__DATA__; const N=D.seq.length; const IMGDIR="__IMGDIR__";
const CH=[["x [m]",[["gap8_x","#ff9f43","Stock GAP8"],["gap8_kf_x","#7ee787","Stock+KF"],["full_srv_x","#39d0ff","Server"],["full_srv_kf_x","#d2a8ff","Server+KF"],["new_xy_x","#facc15","NewXY"],["new_xy_kf_x","#f472b6","NewXY+KF"]]],
["y [m]",[["gap8_y","#ff9f43","Stock GAP8"],["gap8_kf_y","#7ee787","Stock+KF"],["full_srv_y","#39d0ff","Server"],["full_srv_kf_y","#d2a8ff","Server+KF"],["new_xy_y","#facc15","NewXY"],["new_xy_kf_y","#f472b6","NewXY+KF"]]],
["phi [rad]",[["gap8_phi","#ff9f43","Stock GAP8"],["gap8_kf_phi","#7ee787","Stock+KF"],["full_srv_phi","#39d0ff","Server"]]],
["Wi-Fi ping [ms] / RSSI",[["wifi_ping_ms","#ff7b72","ping ms"],["wifi_ping_jitter_ms","#e3b341","ping jitter"]]],
["|Δxy| vs Server [m]",[["diff_xy_srv_minus_gap8","#9ca3af","|Δxy| Srv-Stock"],["diff_xy_srv_minus_new_xy","#facc15","|Δxy| Srv-NewXY"]]]];
let cur=0,timer=null; const T=D.t_s;
const chartsDiv=document.getElementById("charts"); const cvs=[];
CH.forEach(c=>{const cv=document.createElement("canvas");cv.className="ch";cv.width=1100;cv.height=130;chartsDiv.appendChild(cv);cvs.push(cv);
 cv.onmousedown=e=>{seekX(cv,e)};cv.onmousemove=e=>{if(e.buttons)seekX(cv,e)}});
function seekX(cv,e){const r=cv.getBoundingClientRect();const f=(e.clientX-r.left)/r.width;set(Math.round(Math.max(0,Math.min(1,f))*(N-1)))}
function finite(v){return v!==null&&v!==undefined&&isFinite(v)}
function drawChart(i){const [title,ser]=CH[i];const cv=cvs[i],g=cv.getContext("2d");const W=cv.width,H=cv.height;g.clearRect(0,0,W,H);
 let lo=1e9,hi=-1e9;ser.forEach(s=>{const a=D[s[0]];if(!a)return;for(let k=0;k<N;k++){const v=a[k];if(finite(v)){lo=Math.min(lo,v);hi=Math.max(hi,v)}}});
 if(lo>hi){lo=0;hi=1}if(hi-lo<1e-6){hi=lo+1}
 const px=k=>k/(N-1)*W, py=v=>H-6-(v-lo)/(hi-lo)*(H-18);
 ser.forEach(s=>{const a=D[s[0]];if(!a)return;g.strokeStyle=s[1];g.lineWidth=1;g.beginPath();let pen=false;
  for(let k=0;k<N;k++){const v=a[k];if(!finite(v)){pen=false;continue}const x=px(k),y=py(v);if(!pen){g.moveTo(x,y);pen=true}else g.lineTo(x,y)}g.stroke()});
 g.fillStyle="#8b949e";g.fillText(title+"  ["+lo.toFixed(2)+" .. "+hi.toFixed(2)+"]  "+ser.map(s=>s[2]).join(" | "),4,10);
 g.strokeStyle="#fff";g.beginPath();g.moveTo(px(cur),0);g.lineTo(px(cur),H);g.stroke();}
const im=new Image();const ic=document.getElementById("img"),ig=ic.getContext("2d");
const offs=document.createElement("canvas");offs.width=160;offs.height=160;const og=offs.getContext("2d");
function proj(x,y,z){if(!finite(x)||x<=0.05)return null;const K=D.K;let X=-y/x,Y=-z/x;const r2=X*X+Y*Y;const d=1+K.k1*r2;return [K.fx*X*d+K.cx,K.fy*Y*d+K.cy]}
function show(){ig.imageSmoothingEnabled=true;ig.imageSmoothingQuality="high";
 im.onerror=()=>{ig.clearRect(0,0,420,420);ig.fillStyle="#ff7b72";ig.fillText("cannot load "+im.src,6,20)};
 im.onload=()=>{const s=document.getElementById("gain").checked?(D.disp_gain[cur]||1):1;
  ig.clearRect(0,0,420,420);ig.filter="brightness("+s+")";ig.drawImage(im,0,0,420,420);ig.filter="none";
  ig.strokeStyle="#ff4d4d";ig.setLineDash([4,3]);ig.beginPath();ig.moveTo(0,96*420/160);ig.lineTo(420,96*420/160);ig.stroke();ig.setLineDash([]);
  ig.fillStyle="#fff";ig.fillText("gain x"+s.toFixed(1),6,14);
  if(document.getElementById("fn").checked){const k=420/160;
   const a=proj(D.gap8_x[cur],D.gap8_y[cur],D.gap8_z[cur]||0);if(a){ig.strokeStyle="#ff9f43";ig.lineWidth=2;ig.beginPath();ig.arc(a[0]*k,a[1]*k,9,0,7);ig.stroke()}
   if(D.full_srv_detected&&D.full_srv_detected[cur]==1){const b=proj(D.full_srv_x[cur],D.full_srv_y[cur],D.full_srv_z[cur]||0);if(b){ig.strokeStyle="#39d0ff";ig.lineWidth=2;ig.beginPath();ig.moveTo(b[0]*k-9,b[1]*k);ig.lineTo(b[0]*k+9,b[1]*k);ig.moveTo(b[0]*k,b[1]*k-9);ig.lineTo(b[0]*k,b[1]*k+9);ig.stroke()}}
   const zRef=(D.full_srv_detected&&D.full_srv_detected[cur]==1&&finite(D.full_srv_z[cur]))?D.full_srv_z[cur]:0;
   if(D.new_xy_x){const c=proj(D.new_xy_x[cur],D.new_xy_y[cur],zRef);if(c){const cx=c[0]*k,cy=c[1]*k;ig.strokeStyle="#facc15";ig.lineWidth=2;ig.beginPath();ig.moveTo(cx,cy-8);ig.lineTo(cx+8,cy);ig.lineTo(cx,cy+8);ig.lineTo(cx-8,cy);ig.closePath();ig.stroke()}}
   if(D.new_xy_kf_x){const d=proj(D.new_xy_kf_x[cur],D.new_xy_kf_y[cur],zRef);if(d){ig.fillStyle="#f472b6";ig.beginPath();ig.arc(d[0]*k,d[1]*k,3.5,0,7);ig.fill()}}
   ig.lineWidth=1}};
 im.src=IMGDIR+"/"+D.frame_file[cur].split("/").pop();}
const SEC=[["STOCK ONBOARD (GAP8)",["gap8_x","gap8_y","gap8_z","gap8_phi"],"o"],["STOCK ONBOARD + KALMAN",["gap8_kf_x","gap8_kf_y","gap8_kf_z","gap8_kf_phi","gap8_kf_vx","gap8_kf_vy"],"g"],
["NEW XY INT8 (GAP8)",["new_xy_x","new_xy_y"],"y"],["NEW XY + KALMAN",["new_xy_kf_x","new_xy_kf_y","new_xy_kf_vx","new_xy_kf_vy"],"p"],
["SERVER 160x160",["full_srv_detected","full_srv_x","full_srv_y","full_srv_z","full_srv_phi","full_score","full_srv_infer_ms","full_srv_kf_x","full_srv_kf_y","full_srv_kf_phi"],"c"],
["SERVER crop 160x96",["crop_srv_detected","crop_srv_x","crop_srv_y","crop_srv_phi","crop_score","crop_srv_infer_ms"],"m"],
["DIFFERENCES",["diff_x_srv_minus_gap8","diff_y_srv_minus_gap8","diff_xy_srv_minus_gap8","diff_phi_deg_srv_minus_gap8","diff_x_srv_minus_new_xy","diff_y_srv_minus_new_xy","diff_xy_srv_minus_new_xy","diff_x_kf_minus_raw","diff_y_kf_minus_raw","diff_x_new_xy_kf_minus_raw","diff_y_new_xy_kf_minus_raw"],"r"]];
function fmt(v){if(v===null||v===undefined||(typeof v==="number"&&!isFinite(v)))return "—";return typeof v==="number"?(Math.abs(v)>=1000?v.toFixed(0):v.toFixed(4)):v}
function vals(){let h="<table>";h+=`<tr><td class=k>seq / t</td><td>${D.seq[cur]} / ${T[cur].toFixed(3)} s</td></tr>`;
 SEC.forEach(s=>{h+=`<tr class=sec><td colspan=2>${s[0]}</td></tr>`;s[1].forEach(c=>{if(D[c])h+=`<tr><td class=k>${c}</td><td class=${s[2]}>${fmt(D[c][cur])}</td></tr>`})});
 const used=new Set(SEC.flatMap(s=>s[1]).concat(["seq","t_s","frame_file"]));
 h+=`<tr class=sec><td colspan=2>WI-FI / RADIO / STREAM (all other columns)</td></tr>`;
 D.cols.forEach(c=>{if(!used.has(c))h+=`<tr><td class=k>${c}</td><td>${fmt(D[c][cur])}</td></tr>`});
 document.getElementById("vals").innerHTML=h+"</table>"}
function set(i){cur=Math.max(0,Math.min(N-1,i));document.getElementById("sl").value=cur;show();vals();for(let c=0;c<CH.length;c++)drawChart(c)}
const sl=document.getElementById("sl");sl.max=N-1;sl.oninput=()=>set(+sl.value);
document.getElementById("prev").onclick=()=>set(cur-1);document.getElementById("next").onclick=()=>set(cur+1);
document.getElementById("play").onclick=()=>{if(timer){clearInterval(timer);timer=null}else timer=setInterval(()=>set(cur+1),33)};
document.getElementById("gain").onchange=show;document.getElementById("fn").onchange=show;
document.getElementById("gob").onclick=()=>{const k=D.seq.indexOf(+document.getElementById("goto").value);if(k>=0)set(k)};
document.addEventListener("keydown",e=>{if(e.target.tagName=="INPUT"&&e.target.type!="range")return;if(e.key=="ArrowLeft"||e.key=="a")set(cur-1);if(e.key=="ArrowRight"||e.key=="d")set(cur+1);if(e.key=="ArrowUp")set(cur+30);if(e.key=="ArrowDown")set(cur-30)});
function nextWhere(f){for(let k=1;k<=N;k++){const j=(cur+k)%N;if(f(j)){set(j);return}}}
document.getElementById("bigd").onclick=()=>{let b=-1,bi=0;(D.diff_xy_srv_minus_gap8||[]).forEach((v,k)=>{if(finite(v)&&v>b){b=v;bi=k}});set(bi)};
document.getElementById("nxd").onclick=()=>nextWhere(j=>finite(D.diff_xy_srv_minus_gap8[j])&&D.diff_xy_srv_minus_gap8[j]>0.8);
document.getElementById("nxm").onclick=()=>nextWhere(j=>D.full_srv_detected&&D.full_srv_detected[j]==0);
document.getElementById("nxp").onclick=()=>nextWhere(j=>finite(D.wifi_ping_ms[j])&&D.wifi_ping_ms[j]>20);
set(0);
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--out-dir", default=None, help="Default: <session-dir>")
    ap.add_argument("--dory-dir", default="firmware/gap8_streamer/networks/stnet_gap8", help="Optional DORY model dir to overlay + KF (empty to skip)")
    args = ap.parse_args()

    sdir = Path(args.session_dir)
    out_dir = Path(args.out_dir) if args.out_dir else sdir
    out_dir.mkdir(parents=True, exist_ok=True)
    dory_dir = Path(args.dory_dir) if args.dory_dir and args.dory_dir.lower() != "none" else None
    tab = build_frame_table(sdir, dory_dir=dory_dir)
    csv_path = out_dir / "frame_table.csv"
    tab.to_csv(csv_path, index=False)

    from offload.geometry import default_himax_calibration
    cal = default_himax_calibration(160, 160)
    data: dict = {}
    for c in tab.columns:
        s = tab[c]
        if c == "frame_file":
            data[c] = s.astype(str).tolist()
        elif pd.api.types.is_numeric_dtype(s):
            data[c] = [None if not np.isfinite(v) else round(float(v), 4) for v in s.to_numpy(dtype=float)]
    data["cols"] = [c for c in tab.columns if c in data and c not in ("frame_file",)]
    data["K"] = {"fx": float(cal.K[0, 0]), "fy": float(cal.K[1, 1]), "cx": float(cal.K[0, 2]),
                 "cy": float(cal.K[1, 2]), "k1": float(cal.dist[0]) if cal.dist is not None else 0.0}
    import cv2
    gains = []
    for f in tab["frame_file"]:
        im = cv2.imread(str(sdir / f), cv2.IMREAD_GRAYSCALE)
        if im is None or np.percentile(im, 90) >= 25:
            gains.append(1.0)
        else:
            gains.append(round(min(26.0, 170.0 / max(float(np.percentile(im, 95)), 4.0)), 2))
    data["disp_gain"] = gains
    imgdir = os.path.relpath(sdir / "frames_raw", out_dir)
    html = (HTML.replace("__DATA__", json.dumps(data, separators=(",", ":")))
            .replace("__IMGDIR__", imgdir.replace("\\", "/")).replace("__TITLE__", sdir.name))
    html_path = out_dir / "frame_explorer.html"
    html_path.write_text(html, encoding="utf-8")
    print(f"[explorer] {csv_path}  ({len(tab)} rows x {tab.shape[1]} cols)")
    print(f"[explorer] {html_path}")


if __name__ == "__main__":
    main()
