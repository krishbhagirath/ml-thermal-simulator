"""The browser engine must agree with the validated Python solver, and learn cooling correctly."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from thermal_research.physics import fv

APP = Path(__file__).resolve().parents[1] / "app"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def node(code: str):
    r = subprocess.run(["node", "-e", f"const H=require({json.dumps(str(APP / 'heat.js'))});{code}"], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def test_engine_matches_sparse_solver():
    r = node("const r=H.solve({width:10,height:7.5,sheet:0.05,contact:2e4},[{x:1,y:1,w:3,h:2,watts:6},{x:5.5,y:3,w:2,h:3.5,watts:3}],"
             "{air:25,resistance:1.5},40);console.log(JSON.stringify({T:Array.from(r.T),w:r.w,h:r.h,total:r.total,cooler:r.cooler}))")
    h, w = r["h"], r["w"]
    d = 10 / w
    q = np.zeros((h, w))
    yy, xx = (np.arange(h) + 0.5) * d, (np.arange(w) + 0.5) * d
    q[np.ix_((yy > 1) & (yy < 3), (xx > 1) & (xx < 4))] = 6 / (3 * 2 * 1e-6)
    q[np.ix_((yy > 3) & (yy < 6.5), (xx > 5.5) & (xx < 7.5))] = 3 / (2 * 3.5 * 1e-6)
    ref = 25 + 9 * 1.5 + fv.OneLayer(np.full((h, w), 0.05), np.full((h, w), 2e4), d * 1e-3).solve(q)
    assert r["total"] == 9 and np.isclose(r["cooler"], 38.5)
    assert np.abs(np.array(r["T"]).reshape(h, w) - ref).max() < 1e-6


def test_learns_cooling_from_a_slow_noisy_log():
    r = node("""let s=0,x=[],w=[],h=[],P=3,z=1;const rnd=()=>{z=(z*16807)%2147483647;return z/2147483647-0.5};
    let c=3;for(let i=0;i<900;i++){P=(i%300)<150?4:22;c+=(1-Math.exp(-1/45))*(P-c);x.push(i);w.push(P+rnd());h.push(27+2.1*c+0.6*P+rnd()*2)}
    console.log(JSON.stringify(H.learnCooling({seconds:x,watts:w,hottest:h},0.6)))""")
    assert abs(r["resistance"] - 2.1) < 0.15 and abs(r["air"] - 27) < 1.5 and 30 < r["tau"] < 70


def test_refuses_logs_it_cannot_use():
    r = node("""const t=(l)=>{try{H.learnCooling(l,0.5);return 'accepted'}catch(e){return e.message}};const a=[...Array(100).keys()];
    console.log(JSON.stringify([t({seconds:a,watts:a.map(()=>5),hottest:a.map(()=>50)}),t({seconds:a,watts:a.map(i=>i%50),hottest:a.map(i=>90-i%50)})]))""")
    assert "barely changed" in r[0] and "did not rise" in r[1]


def test_a_recording_cut_short_is_flagged_and_still_right_about_now():
    r = node("""const x=[],w=[],h=[];let c=4;for(let i=0;i<360;i++){const P=i<240?4:24;c+=(1-Math.exp(-1/300))*(P-c);x.push(i);w.push(P);h.push(25+2*c+0.5*P)}
    const f=H.learnCooling({seconds:x,watts:w,hottest:h},0.5);console.log(JSON.stringify({...f,true:25+2*c}))""")
    assert r["settled"] < 0.5 and abs(r["cooler"] - r["true"]) < 1.0


def log_node(text: str, extra: str = ""):
    r = subprocess.run(["node", "-e", f"const L=require({json.dumps(str(APP / 'logs.js'))});const t=require('fs').readFileSync(0,'utf8');"
                        f"let o;try{{o=L.read(t)}}catch(e){{o={{error:e.message}}}};{extra}console.log(JSON.stringify(o))"],
                       input=text, capture_output=True, text=True, check=True, encoding="utf-8")
    return json.loads(r.stdout)


def test_reads_hwinfo_logs_past_midnight_and_ignores_footer_and_limits():
    head = 'Date,Time,"P-core 0 [°C]","P-core 0 Distance to TjMAX [°C]","E-core 2 [°C]","CPU Package [°C]","CPU Package Power [W]","IA Cores Power [W]","GT Cores Power [W]","PL1 Power Limit [W]",'
    rows = [f"{31 if i < 20 else 1}.{12 if i < 20 else 1}.2026,{'23:59' if i < 20 else '0:00'}:{(20 + 2 * i) if i < 20 else 2 * (i - 20)}.000,{60 + i},40,55,{61 + i},{5 + i}.5,4,1,28," for i in range(40)]
    o = log_node("\n".join([head, *rows, head, "Intel,,,,,,,,,,"]))
    assert o["source"] == "HWiNFO" and len(o["watts"]) == 40
    assert [c["name"] for c in o["cores"]] == ["P-core 0", "E-core 2"]
    assert o["watts"][0] == 5.5 and o["hottest"][3] == 63  # core sensors win over the package column
    assert all(0 < b - a < 5 for a, b in zip(o["seconds"], o["seconds"][1:]))


def test_log_errors_say_what_to_do():
    assert "CPU Package Power" in log_node('Date,Time,"CPU Package [°C]"\n1.1.2026,1:00:00,50\n1.1.2026,1:00:02,51')["error"]
    assert "not a sensor log" in log_node("hello")["error"]


def test_reads_hybrid_intel_logs_with_two_package_columns():
    head = ('Date,Time,"P-core 0 [\u00b0C]","P-core 0 Distance to TjMAX [\u00b0C]","E-core 2 [\u00b0C]","LP E-core 10 [\u00b0C]","Core Temperatures (avg) [\u00b0C]",'
            '"CPU Package [\u00b0C]","CPU Package [\u00b0C]","CPU Package Power [W]","IA Cores Power [W]","GT Cores Power [W]",')
    rows = [f"23.1.2027,9:50:{i:02d}.483,70,40,61,50,60,71,99,{10 + i / 10},6,1," for i in range(30)]
    o = log_node("\n".join([head, *rows, head, "CPU [#0]: Intel Core Ultra 7 155U: Enhanced,,,"]))
    assert [c["name"] for c in o["cores"]] == ["P-core 0", "E-core 2", "LP E-core 10"]
    assert o["hottest"][0] == 70 and len(o["watts"]) == 30 and o["split"]["cores"] == 6


def test_every_layout_fits_its_chip_without_overlaps():
    r = subprocess.run(["node", "-e", f"const fs=require('fs');eval(fs.readFileSync({json.dumps(str(APP / 'presets.js'))},'utf8')+';globalThis.P=PRESETS');console.log(JSON.stringify(P))"],
                       capture_output=True, text=True, check=True, encoding="utf-8")
    for p in json.loads(r.stdout):
        W, H, B = p["chip"]["width"], p["chip"]["height"], p["blocks"]
        for b in B:
            assert b["x"] >= 0 and b["y"] >= 0 and b["x"] + b["w"] <= W + 1e-6 and b["y"] + b["h"] <= H + 1e-6, (p["id"], b["name"])
        for i, a in enumerate(B):
            for b in B[i + 1:]:
                ox = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
                oy = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
                assert ox <= 0.03 or oy <= 0.03, (p["id"], a["name"], b["name"], ox, oy)
