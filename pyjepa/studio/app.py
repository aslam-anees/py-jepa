"""pyjepa studio: watch training, look inside models, simulate and plan. One file.

    pyjepa studio [runs_folder] [--port 8400]

Needs streamlit, numpy and pillow. Install pyjepa to train and open models. Gymnasium, scipy
(MATLAB files) and onnx are used when present. The simulator works with NumPy alone.
"""

from __future__ import annotations

import base64
import hashlib
import html
import importlib.metadata
import importlib.util
import io
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from pyjepa.io import ModelError as Problem

# ══════════════════════════════════════════════════════════════════════════════
# 1. Worlds. NumPy only. step() takes batches: states (N, ns), actions (N, na)
# ══════════════════════════════════════════════════════════════════════════════
from pyjepa.sim.worlds import (
    WORLDS,
    Dynamics,
    Latent,
    cem,
    clips,
    collect,
    control,
    imagine,
    random_actions,
    tensor,
)


def write_json(path, value):
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf8")
    tmp.replace(path)


def train_worker(folder):
    folder = Path(folder)
    info = json.loads((folder / "studio.json").read_text(encoding="utf8"))
    spec = info["spec"]

    def heartbeat():
        while True:
            (folder / "alive").touch()
            time.sleep(3)

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        import torch

        import pyjepa

        torch.set_num_threads(min(4, torch.get_num_threads()))
        torch.manual_seed(spec["seed"])
        size, kind = spec["img_size"], spec["kind"]
        options = dict(encoder=spec["encoder"], img_size=size, patch_size=spec["patch_size"])
        val, extra = None, {}
        if kind == "lewm":
            world = WORLDS[spec["world"]]
            options.update(action_dim=world.na)
            window, count = 3 + spec.get("ahead", 4), spec["samples"]
            from pyjepa.sim import collect as sample_windows
            from pyjepa.sim import make

            env = make(spec["world"], size=size)
            cut = max(spec["batch_size"], count // 10)

            def split(n, seed):
                rows = sample_windows(env, episodes=(n + 3) // 4, num_preds=window - 3, seed=seed)
                return {key: value[:n] for key, value in rows.items()}

            data = split(count - cut, spec["seed"])
            val = split(cut, spec["seed"] + 1)
            steps = -((cut - count) // spec["batch_size"])
        elif spec.get("folder"):
            images = sum(
                p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
                for p in Path(spec["folder"]).rglob("*")
            )
            data, steps = spec["folder"], max(1, -(-images // spec["batch_size"]))
        else:
            world = WORLDS[spec["world"]]
            s, _ = collect(world, spec["samples"] // 8 + 1, 7, spec["seed"])
            x = world.render(s.reshape(-1, world.ns), size)[: spec["samples"]]
            data = torch.from_numpy(x).float() / 255
            if kind == "lejepa":
                light = 0.8 + 0.2 * torch.rand(len(data), 1, 1, 1)
                data = torch.stack([(data + 0.05 * torch.randn_like(data)).clamp(0, 1), data * light], 1)
            cut = max(spec["batch_size"], len(data) // 10)
            data, val = data[cut:], data[:cut]
            steps = -(-len(data) // spec["batch_size"])

        info["steps"] = 0 if spec.get("folder") else steps * spec["epochs"]
        write_json(folder / "studio.json", info)

        class Stop(pyjepa.Callback):
            def on_epoch_end(self, trainer, metrics):
                if (folder / "STOP").exists():
                    trainer.stop_training = True

        run = pyjepa.JEPA(kind, **options)
        if kind == "lewm":
            from pyjepa.training.lewm import LeWMConfig

            extra["objective"] = LeWMConfig(
                lr=spec["lr"], num_preds=window - 3, sigreg_weight=0.09, sigreg_num_proj=256
            )
        run.fit(
            data,
            validation_data=val,
            epochs=spec["epochs"],
            batch_size=spec["batch_size"],
            lr=spec["lr"],
            seed=spec["seed"],
            output_dir=str(folder),
            log_every=max(1, steps // 20),
            callbacks=[pyjepa.CollapseMonitor(every=max(1, steps // 2)), Stop()],
            progress=False,
            **extra,
        )
        info["state"] = "stopped" if (folder / "STOP").exists() else "done"
    except BaseException as error:  # Record every failure so the interface can explain it.
        info.update(state="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        info["ended"] = time.time()
        (folder / "alive").unlink(missing_ok=True)
        write_json(folder / "studio.json", info)


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    train_worker(sys.argv[sys.argv.index("--train") + 1])
    sys.exit()

# Look. Milky white, pure black and blueprint blue. Orange and green are only dots.
MILK, INK, BLUE = "#FBFAF6", "#000000", "#1C3FB4"
FONT = '-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Segoe UI Variable Display", "Segoe UI", sans-serif'
THEME = {
    "theme.base": "light",
    "theme.primaryColor": BLUE,
    "theme.backgroundColor": MILK,
    "theme.secondaryBackgroundColor": "#F1EFE8",
    "theme.textColor": INK,
    "theme.borderColor": "#E4E1D8",
    "theme.baseRadius": "10px",
    "theme.buttonRadius": "10px",
    "theme.showWidgetBorder": True,
}


def launch():
    """Start Streamlit with the studio's settings and open the browser."""
    import argparse
    import urllib.request
    import webbrowser

    cli = argparse.ArgumentParser(
        prog="pyjepa studio", description="Watch training, look inside models, simulate and plan."
    )
    cli.add_argument("runs", nargs="?", default="runs", help="folder with pyjepa runs (default: runs)")
    cli.add_argument("--port", type=int, default=8400, help="port of the web page (default: 8400)")
    cli.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = cli.parse_args()

    def free(port):
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", port)) != 0

    port = next((p for p in range(args.port, min(65536, args.port + 50)) if free(p)), None)
    if port is None:
        sys.exit(f"No free port between {args.port} and {args.port + 49}.")
    if port != args.port:
        print(f"Port {args.port} is busy, so the studio uses {port}.")
    options = {
        "server.port": port, "server.address": "127.0.0.1", "server.headless": "true", "server.fileWatcherType": "none",
        "server.maxUploadSize": 512, "browser.gatherUsageStats": "false", "client.toolbarMode": "minimal", **THEME,
    }  # fmt: skip
    command = [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())]
    for key, value in options.items():
        command += [f"--{key}", str(value).lower() if isinstance(value, bool) else str(value)]
    url = f"http://localhost:{port}"
    server = subprocess.Popen(
        command, env={**os.environ, "PYJEPA_RUNS": str(Path(args.runs).expanduser().resolve())}
    )
    try:
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1):
                    break
            except OSError:
                if server.poll() is not None:
                    return server.returncode
                time.sleep(0.25)
        else:
            server.terminate()
            server.wait()
            sys.exit("Studio failed to become ready. Check the server log.")
        print(f"pyjepa studio: {url}  (Ctrl+C to stop)", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        return server.wait()
    except KeyboardInterrupt:
        server.terminate()
        return 0


if __name__ == "__main__" and "streamlit" not in sys.modules:
    sys.exit(launch())

import streamlit as st  # noqa: E402  The worker and the launcher start without it.

# ══════════════════════════════════════════════════════════════════════════════
# 3. Look
# ══════════════════════════════════════════════════════════════════════════════

CSS = """
<style>
:root{--milk:#FBFAF6;--ink:#000;--blue:#1C3FB4;--soft:rgba(0,0,0,.58);--faint:rgba(0,0,0,.45);--line:rgba(0,0,0,.08);
--font:FONT;--ease:cubic-bezier(.2,.8,.2,1);--shadow:0 1px 1px rgba(0,0,0,.03),0 10px 30px -12px rgba(20,28,60,.13)}
html,body,.stApp,button,input,textarea,h1,h2,h3,[role="dialog"],[data-testid="stMarkdownContainer"],[data-testid="stCaptionContainer"],p{font-family:var(--font);-webkit-font-smoothing:antialiased}
.stApp{background:radial-gradient(1100px 620px at 88% -12%,#E9EDFA 0,transparent 62%),linear-gradient(180deg,#FCFBF8,#F5F3ED)}
header[data-testid="stHeader"]{background:transparent;height:2.6rem}
[data-testid="stMainBlockContainer"]{max-width:1480px;padding:2.1rem 2.2rem 4rem}
[data-testid="stSidebar"]{background:rgba(243,241,234,.72);backdrop-filter:blur(28px) saturate(170%);-webkit-backdrop-filter:blur(28px) saturate(170%);border-right:1px solid var(--line)}
[data-testid="stSidebarHeader"]{height:3.2rem;padding-bottom:0;margin-bottom:0;position:relative}
[data-testid="stSidebarHeader"]::before{content:"";position:absolute;left:0;top:21px;width:12px;height:12px;border-radius:50%;background:#000;box-shadow:20px 0 0 var(--blue),40px 0 0 #fff,40px 0 0 .5px rgba(0,0,0,.28)}
[data-testid="stSidebarNav"]{padding-top:.2rem}
[data-testid="stNavSectionHeader"]{font-size:.7rem!important;font-weight:600!important;color:var(--faint)!important;letter-spacing:.01em}
[data-testid="stSidebarNavLink"]{border-radius:8px;padding:.32rem .6rem;transition:background .18s var(--ease)}
[data-testid="stSidebarNavLink"]:hover{background:rgba(0,0,0,.05)}
[data-testid="stSidebarNavLink"] span{color:#1a1a1a;font-size:.86rem}
[data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"]{color:var(--blue);font-size:1.12rem}
[data-testid="stSidebarNavLink"][aria-current="page"]{background:var(--blue)}
[data-testid="stSidebarNavLink"][aria-current="page"] span{color:#fff!important;font-weight:550}
[data-testid="stSidebarNavLink"]:active{transform:scale(.985)}
h1,h2,h3,h4{letter-spacing:-.022em!important;font-weight:600!important}
.pg h1{font-size:1.9rem;line-height:1.12;margin:0;padding:0;font-weight:600}
.pg p{margin:.25rem 0 0;color:var(--soft);font-size:.92rem;max-width:62ch}
div[class*="st-key-card_"]{background:rgba(255,255,255,.86);border:1px solid var(--line);border-radius:18px;padding:1.05rem 1.2rem 1.15rem;box-shadow:var(--shadow);animation:rise .5s var(--ease) backwards}
div[class*="st-key-card_blue"]{background:var(--blue);border-color:transparent;box-shadow:0 18px 40px -18px rgba(28,63,180,.65)}
div[class*="st-key-card_flush"]{padding:0;overflow:hidden}
[data-testid="stLayoutWrapper"]:has(>div[class*="st-key-card_flush"]){flex:0 0 auto}
div[class*="st-key-bar_"]{background:rgba(255,255,255,.72);backdrop-filter:blur(20px) saturate(160%);-webkit-backdrop-filter:blur(20px) saturate(160%);border:1px solid var(--line);border-radius:14px;padding:.55rem .8rem;box-shadow:var(--shadow)}
@keyframes rise{from{opacity:0;transform:translateY(9px)}to{opacity:1;transform:none}}
@keyframes pop{from{opacity:0;transform:scale(.965) translateY(8px)}}
@keyframes breathe{50%{opacity:.35}}
.t{font-size:.86rem;font-weight:600;color:var(--ink);letter-spacing:-.005em;margin:0}
.t small{font-weight:400;color:var(--soft);font-size:.78rem;margin-left:.4rem}
.st{min-width:0}
.st .l{font-size:.75rem;color:var(--soft);display:flex;align-items:center;gap:.4rem;white-space:nowrap}
.st .v{font-size:2.05rem;font-weight:300;letter-spacing:-.045em;line-height:1.18;font-variant-numeric:tabular-nums;white-space:nowrap}
.st .v sup{font-size:.74rem;font-weight:500;letter-spacing:0;margin-left:.22rem;color:var(--soft);vertical-align:super;line-height:0}
.st .n{font-size:.75rem;color:var(--soft);line-height:1.35}
.row{display:grid;grid-auto-flow:column;grid-auto-columns:1fr;gap:1.1rem}
.row>.st+.st{border-left:1px solid var(--line);padding-left:1.1rem}
.on-blue,.on-blue *{color:#fff!important}.on-blue .l,.on-blue .n,.on-blue sup,.on-blue p{color:rgba(255,255,255,.8)!important}
.on-blue .st+.st{border-color:rgba(255,255,255,.2)!important}
.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:#B9B5AA;flex:none}
.dot.ok{background:#2FA84F}.dot.warn{background:#F0721B}.dot.live{background:var(--blue);animation:breathe 1.5s ease infinite}.on-blue .dot.live{background:#fff}
.chip{display:inline-flex;align-items:center;gap:.38rem;border-radius:99px;padding:.16rem .62rem;font-size:.74rem;font-weight:500;background:rgba(0,0,0,.055);color:#111;white-space:nowrap}
.bar{height:6px;border-radius:9px;background:rgba(0,0,0,.08);overflow:hidden;margin:.55rem 0}
.bar i{display:block;height:100%;background:var(--blue);border-radius:9px;transition:width .8s var(--ease)}
.on-blue .bar{background:rgba(255,255,255,.22)}.on-blue .bar i{background:#fff}
.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:0;margin:.3rem 0 .1rem}
.steps div{position:relative;font-size:.8rem;padding:1.5rem .8rem 0 0;color:var(--soft)}
.steps div b{display:block;color:var(--ink);font-weight:600}
.steps div::before{content:"";position:absolute;left:0;right:0;top:.45rem;height:2px;background:rgba(0,0,0,.1)}
.steps div::after{content:"";position:absolute;left:0;top:.16rem;width:.66rem;height:.66rem;border-radius:50%;background:#fff;border:2px solid rgba(0,0,0,.22);box-sizing:border-box}
.steps .done::before{background:var(--blue)}.steps .done::after{background:var(--blue);border-color:var(--blue)}
.kv{display:grid;grid-template-columns:auto 1fr;gap:.34rem 1rem;font-size:.82rem}.kv span{color:var(--soft)}.kv b{font-weight:500;text-align:right;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
.tw{overflow-x:auto}.tb{width:100%;border-collapse:collapse;font-size:.82rem;font-variant-numeric:tabular-nums}
.tb th{font-weight:500;color:var(--soft);text-align:left;font-size:.74rem;padding:.3rem .8rem .45rem 0;border-bottom:1px solid var(--line)}
.tb td{padding:.5rem .8rem .5rem 0;border-bottom:1px solid var(--line)}.tb tr:last-child td{border:0}
.verdict{display:flex;gap:.9rem;align-items:flex-start}.verdict b{font-size:1.35rem;font-weight:600;letter-spacing:-.02em;display:block}.verdict p{margin:.15rem 0 0;color:var(--soft);font-size:.88rem;line-height:1.45;max-width:70ch}
.verdict .dot{width:14px;height:14px;margin-top:.5rem}
.thumbs{display:grid;grid-template-columns:repeat(auto-fill,minmax(76px,1fr));gap:.55rem}.thumbs figure{margin:0;font-size:.72rem;color:var(--soft)}.thumbs img{width:100%;border-radius:10px;border:1px solid var(--line);image-rendering:pixelated;display:block}
.empty{text-align:center;padding:2.2rem 1rem 1.4rem}.empty b{font-size:1.15rem;font-weight:600;letter-spacing:-.02em}.empty p{color:var(--soft);margin:.3rem auto 0;max-width:46ch;font-size:.9rem}
.stButton button,.stDownloadButton button,[data-testid="stPopoverButton"]{border-radius:10px;border:1px solid rgba(0,0,0,.12);background:#fff;font-weight:500;font-size:.86rem;min-height:2.15rem;padding:.2rem .85rem;box-shadow:0 1px 1px rgba(0,0,0,.04);transition:transform .16s var(--ease),background .16s,box-shadow .16s}
.stButton button:hover,.stDownloadButton button:hover,[data-testid="stPopoverButton"]:hover{background:#F6F4EE;border-color:rgba(0,0,0,.18);color:#000}
.stButton button:active,.stDownloadButton button:active{transform:scale(.97)}
button[data-testid="stBaseButton-primary"]{background:var(--blue);border-color:var(--blue);color:#fff;box-shadow:0 6px 16px -8px rgba(28,63,180,.9)}
button[data-testid="stBaseButton-primary"]:hover{background:#17359A;color:#fff}
button[data-testid="stBaseButton-tertiary"]{background:transparent;border-color:transparent;box-shadow:none}
button:focus-visible,a:focus-visible{outline:3px solid rgba(28,63,180,.38)!important;outline-offset:2px}
[data-testid="stWidgetLabel"] p{font-size:.78rem;color:var(--soft)}
[data-testid="stExpander"] details{border-radius:14px;border-color:var(--line);background:rgba(255,255,255,.6)}
[data-testid="stExpander"] summary p{font-size:.86rem;font-weight:500}
[data-testid="stFileUploaderDropzone"]{border-radius:16px;border:1.5px dashed rgba(28,63,180,.38);background:rgba(28,63,180,.035);transition:background .2s}
[data-testid="stFileUploaderDropzone"]:hover{background:rgba(28,63,180,.08)}
[data-testid="stDialog"]{background:rgba(14,20,44,.3)!important;backdrop-filter:blur(10px) saturate(120%);-webkit-backdrop-filter:blur(10px) saturate(120%);animation:fade .22s ease}@keyframes fade{from{opacity:0}}
div[role="dialog"]{animation:pop .32s var(--ease);border-radius:22px!important;box-shadow:0 40px 90px -20px rgba(0,0,0,.4)!important}
[data-testid="stAlert"]>div{border-radius:12px}
pre,code{font-family:ui-monospace,"SF Mono","Cascadia Code",Consolas,monospace!important;font-size:.8rem!important}
[data-testid="stMarkdownContainer"] code{color:var(--blue)!important;background:rgba(28,63,180,.07)!important;border-radius:6px}
[data-testid="stCode"] pre{border-radius:12px;padding:.7rem .85rem}[data-testid="stCode"] span{color:#111!important}
[data-testid="stColumn"]>[data-testid="stVerticalBlock"]{height:100%}
[data-testid="stColumn"]>[data-testid="stVerticalBlock"]>[data-testid="stLayoutWrapper"]:last-child:has(>div[class*="st-key-card_"]){flex:1 1 auto}
[data-testid="stLayoutWrapper"]:last-child>div[class*="st-key-card_"]:not([class*="card_flush"]){height:100%}
.tb td,.tb th{white-space:nowrap}
[data-stale="true"]{opacity:1!important;transition:none!important}
@media(max-width:900px){.row{grid-auto-flow:row;grid-template-columns:1fr 1fr}.row>.st+.st{border:0;padding:0}[data-testid="stMainBlockContainer"]{padding:2.6rem 1rem 3rem}.steps{grid-template-columns:1fr 1fr;row-gap:.8rem}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
""".replace("FONT", FONT)

# ══════════════════════════════════════════════════════════════════════════════
# 4. Client-side components. Play, scrub, hover and zoom never call Python
# ══════════════════════════════════════════════════════════════════════════════

SCENE_CSS = """
:host{display:block}*{box-sizing:border-box}
.s{position:relative;font-family:FONT;border-radius:18px;overflow:hidden;color:#000;user-select:none;-webkit-user-select:none;background:radial-gradient(120% 90% at 50% 8%,#FFFFFF 0,#F0EEE8 58%,#DEDDD9 100%);outline:none}
.s.blue{color:#fff;background:radial-gradient(120% 95% at 50% 12%,#2B52D0 0,#1C3FB4 48%,#142E88 100%)}
.s:focus-visible{box-shadow:inset 0 0 0 3px rgba(28,63,180,.5)}
.s:fullscreen{border-radius:0;height:100vh!important}
canvas{display:block}.v{position:absolute;inset:0;width:100%;height:100%;touch-action:none;cursor:grab}.v:active{cursor:grabbing}
.top{position:absolute;left:16px;right:16px;top:14px;display:flex;justify-content:space-between;align-items:flex-start;pointer-events:none;gap:10px}
.top>div{display:flex;gap:6px;flex-wrap:wrap}
.k{display:inline-flex;gap:7px;align-items:center;font-size:12px;padding:5px 11px;border-radius:99px;background:rgba(255,255,255,.66);backdrop-filter:blur(14px) saturate(160%);-webkit-backdrop-filter:blur(14px) saturate(160%)}
.k i{width:14px;height:3px;border-radius:3px;background:#1C3FB4}.k.g i{background:repeating-linear-gradient(90deg,#000 0 4px,transparent 4px 6px)}
.blue .k{background:rgba(255,255,255,.14)}.blue .k i{background:#fff}.blue .k.g i{background:repeating-linear-gradient(90deg,#fff9 0 4px,transparent 4px 6px)}
button{font:500 12px FONT;color:inherit;border:0;background:rgba(255,255,255,.66);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);border-radius:99px;height:28px;min-width:28px;padding:0 7px;cursor:pointer;pointer-events:auto;display:inline-flex;align-items:center;justify-content:center;transition:background .16s,transform .16s}
button:hover{background:#fff}.blue button{background:rgba(255,255,255,.15)}.blue button:hover{background:rgba(255,255,255,.28)}button:active{transform:scale(.94)}
button:focus-visible{outline:3px solid rgba(28,63,180,.5);outline-offset:1px}.blue button:focus-visible{outline-color:#fff}
button svg{width:14px;height:14px;fill:none;stroke:currentColor;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round}
.hud{position:absolute;left:20px;bottom:86px;display:flex;gap:30px;pointer-events:none}
.hud div span{display:block;font-size:11.5px;opacity:.62}.hud div b{font-size:38px;font-weight:300;letter-spacing:-.045em;line-height:1.1;font-variant-numeric:tabular-nums}.hud div sup{font-size:12px;opacity:.62;margin-left:4px;line-height:0;vertical-align:super}
.tl{position:absolute;left:12px;right:12px;bottom:12px;height:58px;border-radius:14px;display:flex;align-items:center;gap:10px;padding:0 12px 0 10px;background:rgba(255,255,255,.62);backdrop-filter:blur(18px) saturate(170%);-webkit-backdrop-filter:blur(18px) saturate(170%)}
.blue .tl{background:rgba(255,255,255,.12)}
.tl canvas{flex:1;height:58px;min-width:0;cursor:ew-resize;touch-action:none}
.play{width:36px;height:36px;padding:0;background:#1C3FB4!important;color:#fff;flex:none}.blue .play{background:#fff!important;color:#1C3FB4}.play svg{fill:currentColor;stroke:none;width:15px;height:15px}
.sp{display:flex;gap:1px;flex:none}.sp button{background:none;backdrop-filter:none;min-width:30px;padding:0 5px;opacity:.55}.sp button.on{opacity:1;font-weight:650}
.off .tl,.off .hud{display:none}
@media(max-width:640px){.hud{gap:16px;bottom:80px}.hud div b{font-size:26px}.sp{display:none}}
""".replace("FONT", FONT)

SCENE_HTML = """<div class="s off" tabindex="0" role="application" aria-label="3D view. Drag to orbit, space to play, arrows to step">
<canvas class="v"></canvas><div class="top"><div class="keys"></div><div>
<button class="paper" title="Paper or blueprint" aria-label="Switch paper and blueprint"><svg viewBox="0 0 16 16"><path d="M2 5l6-3 6 3-6 3zM2 8.5l6 3 6-3M2 11.5l6 3 6-3"/></svg></button>
<button class="home" title="Reset view" aria-label="Reset view"><svg viewBox="0 0 16 16"><path d="M3 8a5 5 0 1 0 1.6-3.7M3 2.5v3h3"/></svg></button>
<button class="full" title="Full screen" aria-label="Full screen"><svg viewBox="0 0 16 16"><path d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10"/></svg></button></div></div>
<div class="hud"></div><div class="tl"><button class="play" aria-label="Play or pause"></button><canvas class="r"></canvas>
<div class="sp"><button data-s="1" class="on">1x</button><button data-s="2">2x</button><button data-s="5">5x</button></div></div></div>"""

SCENE_JS = r"""
const TAU=Math.PI*2;
const mul=(a,b)=>{const o=new Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o};
const T=(x,y,z)=>[1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1];
const Rz=a=>{const c=Math.cos(a),s=Math.sin(a);return[c,s,0,0,-s,c,0,0,0,0,1,0,0,0,0,1]}, Ry=a=>{const c=Math.cos(a),s=Math.sin(a);return[c,0,-s,0,0,1,0,0,s,0,c,0,0,0,0,1]}, Rx=a=>{const c=Math.cos(a),s=Math.sin(a);return[1,0,0,0,0,c,s,0,0,-s,c,0,0,0,0,1]};
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]], cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]], dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2], nor=a=>{const l=Math.hypot(...a)||1;return a.map(v=>v/l)};
const lerp=(a,b,t)=>a+(b-a)*t, clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const look=(e,t)=>{const z=nor(sub(e,t)),x=nor(cross([0,0,1],z)),y=cross(z,x);return[x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,e),-dot(y,e),-dot(z,e),1]};
const persp=(f,a,n,r)=>{const k=1/Math.tan(f/2);return[k/a,0,0,0,0,k,0,0,0,0,(r+n)/(n-r),-1,0,0,2*r*n/(n-r),0]};

function lathe(p,seg=44,k=14){const v=[],ix=[],n=p.length;let len=0;
 const sn=p.slice(1).map((q,i)=>{const dr=q[0]-p[i][0],dz=q[1]-p[i][1],l=Math.hypot(dr,dz)||1;return[dz/l,-dr/l]});
 for(let i=0;i<n-1;i++){const d=Math.hypot(p[i+1][0]-p[i][0],p[i+1][1]-p[i][1]);
  const mix=(a,b)=>b&&a[0]*b[0]+a[1]*b[1]>.75?[(a[0]+b[0])/2,(a[1]+b[1])/2]:a, na=mix(sn[i],sn[i-1]), nb=mix(sn[i],sn[i+1]);
  for(let j=0;j<=seg;j++){const a=j/seg*TAU,c=Math.cos(a),s=Math.sin(a);
   v.push(p[i][0]*c,p[i][0]*s,p[i][1],na[0]*c,na[0]*s,na[1],j/seg*k,len*22, p[i+1][0]*c,p[i+1][0]*s,p[i+1][1],nb[0]*c,nb[0]*s,nb[1],j/seg*k,(len+d)*22)}
  const b=i*(seg+1)*2;for(let j=0;j<seg;j++){const q=b+j*2;ix.push(q,q+2,q+1,q+1,q+2,q+3)}len+=d}
 return[v,ix]}
function box(hx,hy,hz,r=.012,k=22){const h=[hx,hy,hz],v=[],ix=[];r=Math.min(r,hx,hy,hz);
 const ts=H=>{const o=[];for(let i=0;i<=4;i++)o.push(-H+r*(1-Math.cos(i/4*Math.PI/2)));for(let i=4;i>=0;i--)o.push(H-r*(1-Math.cos(i/4*Math.PI/2)));return o};
 for(let ax=0;ax<3;ax++)for(const sg of[-1,1]){const u=(ax+1)%3,w=(ax+2)%3,A=ts(h[u]),B=ts(h[w]),b=v.length/8;
  A.forEach(a=>B.forEach(c=>{const p=[0,0,0];p[ax]=sg*h[ax];p[u]=a;p[w]=c;const q=p.map((x,i)=>clamp(x,-(h[i]-r),h[i]-r)),m=nor(sub(p,q));v.push(...q.map((x,i)=>x+m[i]*r),...m,a*k,c*k)}));
  const nb=B.length;for(let i=0;i<A.length-1;i++)for(let j=0;j<nb-1;j++){const q=b+i*nb+j;sg>0?ix.push(q,q+nb,q+1,q+1,q+nb,q+nb+1):ix.push(q,q+1,q+nb,q+1,q+nb+1,q+nb)}}
 return[v,ix]}
const drum=(r,h,c=.008)=>[[0,-h],[r-c,-h],[r-c*.3,-h+c*.3],[r,-h+c],[r,h-c],[r-c*.3,h-c*.3],[r-c,h],[0,h]];

const VS=`#version 300 es
layout(location=0)in vec3 p;layout(location=1)in vec3 n;layout(location=2)in vec2 u;uniform mat4 V,M;out vec3 P,N;out vec2 U;void main(){vec4 w=M*vec4(p,1.);P=w.xyz;N=mat3(M)*n;U=u;gl_Position=V*w;}`;
const FS=`#version 300 es
precision highp float;in vec3 P,N;in vec2 U;uniform vec3 C,L,E;uniform vec4 K;uniform float G;out vec4 o;void main(){
if(G>1.5){o=vec4(C*K.y,K.y);return;}
vec3 n=normalize(N),v=normalize(E-P),l=normalize(vec3(.42,-.52,.86));float d=max(dot(n,l),0.);
float s=mix(1.,.5+.17*(.5+.5*n.z)+.42*d,K.z),sp=pow(max(dot(n,normalize(l+v)),0.),42.)*.3*K.z;
vec2 w=max(fwidth(U),1e-4),g=abs(fract(U-.5)-.5)/w;float a=(1.-min(min(g.x,g.y),1.))*smoothstep(.55,.12,max(w.x,w.y)),r=pow(1.-abs(dot(n,v)),3.);
vec3 c=mix(C*s+sp,L,clamp(a*K.x+r*K.w,0.,1.));float q=G>.5?K.y*(.07+.93*max(a*.75,r)):K.y;o=vec4(c*q,q);}`;
const FF=`#version 300 es
precision highp float;in vec3 P,N;in vec2 U;uniform vec3 L;uniform vec4 K;out vec4 o;float g(float s,float t){vec2 q=P.xy/s,w=fwidth(q),d=abs(fract(q-.5)-.5)/w;return(1.-min(min(d.x,d.y)/t,1.))*smoothstep(.5,.1,max(w.x,w.y));}
void main(){float f=smoothstep(K.w,.35,length(P.xy)),a=max(g(.1,1.)*K.x,g(.5,1.3)*K.y)*f;o=vec4(L*a,a);}`;
const LV=`#version 300 es
layout(location=0)in vec2 q;layout(location=1)in vec3 a;layout(location=2)in vec3 b;layout(location=3)in vec4 c;layout(location=4)in float w;uniform mat4 V;uniform vec2 R;out vec4 k;out float e;
void main(){vec4 A=V*vec4(a,1.),B=V*vec4(b,1.);vec2 d=normalize((B.xy/B.w-A.xy/A.w)*R+1e-5);vec4 p=mix(A,B,q.x);p.xy+=(vec2(-d.y,d.x)*q.y*(w+1.)+d*(q.x*2.-1.)*w*.4)/R*p.w;p.z-=.0012*p.w;gl_Position=p;k=c;e=q.y*(w+1.)/max(w,.01);}`;
const LF=`#version 300 es
precision highp float;in vec4 k;in float e;out vec4 o;void main(){float a=k.a*smoothstep(1.35,.7,abs(e));o=vec4(k.rgb*a,a);}`;

const PAL={paper:{body:[.13,.28,.78],line:[.62,.74,1],pale:[.93,.925,.91],pline:[.62,.63,.66],dark:[.035,.035,.045],ghost:[.05,.05,.08],floor:[.1,.16,.36],fk:[.09,.17],shadow:.05,real:[.11,.25,.71],imag:[0,0,0],goal:[0,0,0],lk:.55,pk:.4},
 blue:{body:[.97,.97,.95],line:[.16,.3,.78],pale:[.2,.36,.86],pline:[.75,.83,1],dark:[.02,.04,.16],ghost:[.9,.94,1],floor:[1,1,1],fk:[.13,.26],shadow:.035,real:[1,1,1],imag:[.75,.84,1],goal:[1,1,1],lk:.5,pk:.6}};

function create(root){
 const $=q=>root.querySelector(q), view=$(".v"), ruler=$(".r"), rc=ruler.getContext("2d"), calm=matchMedia("(prefers-reduced-motion: reduce)").matches;
 const A={t:0,play:false,speed:1,blue:false,touched:false,dirty:true,d:null,yaw:-.9,pitch:.3,dist:2.6,vy:0,vp:0,aim:[0,0,.4]};
 let gl,M={},P={},buf,raf=0,last=0,img=null,ctx2=null,W=0,H=0,dpr=1,visible=true,frames=[];
 const icon=()=>{$(".play").innerHTML=A.play?'<svg viewBox="0 0 16 16"><rect x="3" y="2" width="3.6" height="12" rx="1"/><rect x="9.4" y="2" width="3.6" height="12" rx="1"/></svg>':'<svg viewBox="0 0 16 16"><path d="M4 2.2v11.6c0 .6.6.9 1.1.6l8.8-5.7c.5-.3.5-1 0-1.3L5.1 1.6C4.6 1.3 4 1.6 4 2.2z"/></svg>'};
 const wake=()=>{A.dirty=true;if(!raf&&root.isConnected)raf=requestAnimationFrame(tick)};
 function program(v,f){const p=gl.createProgram();for(const[t,s]of[[gl.VERTEX_SHADER,v],[gl.FRAGMENT_SHADER,f]]){const h=gl.createShader(t);gl.shaderSource(h,s);gl.compileShader(h);if(!gl.getShaderParameter(h,gl.COMPILE_STATUS))console.error(gl.getShaderInfoLog(h));gl.attachShader(p,h)}gl.linkProgram(p);const u={};for(let i=0;i<gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i++){const n=gl.getActiveUniform(p,i).name;u[n]=gl.getUniformLocation(p,n)}return{p,u}}
 function mesh([v,ix]){const a=gl.createVertexArray();gl.bindVertexArray(a);gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(v),gl.STATIC_DRAW);[[0,3,0],[1,3,12],[2,2,24]].forEach(([l,n,o])=>{gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,n,gl.FLOAT,false,32,o)});gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint16Array(ix),gl.STATIC_DRAW);return{a,n:ix.length}}
 function init(){gl=view.getContext("webgl2",{antialias:true,stencil:true,alpha:true,premultipliedAlpha:true});if(!gl){view.title="WebGL2 is not available in this browser";return}
  P.m=program(VS,FS);P.f=program(VS,FF);P.l=program(LV,LF);
  M={floor:mesh([[-4,-4,0,0,0,1,0,0,4,-4,0,0,0,1,1,0,4,4,0,0,0,1,1,1,-4,4,0,0,0,1,0,1],[0,1,2,0,2,3]]),
   plinth:mesh(box(.27,.27,.055,.02)),flange:mesh(lathe([[0,0],[.165,0],[.17,.005],[.17,.03],[.165,.035],[.135,.04],[.128,.05],[.128,.075],[0,.075]],52,26)),
   turret:mesh(lathe([[0,0],[.118,0],[.122,.006],[.12,.06],[.105,.1],[.08,.125],[0,.13]],52,22)),yoke:mesh(box(.05,.09,.085,.03,30)),
   hub:mesh(lathe(drum(.082,.118,.016),44,18)),cap:mesh(lathe(drum(.045,.126,.006),36,8)),upper:mesh(lathe([[0,-.03],[.05,-.028],[.064,.02],[.066,.1],[.056,.2],[.047,.34],[.046,.42],[.054,.47],[.05,.5],[0,.51]],36,16)),
   hub2:mesh(lathe(drum(.066,.09,.014),40,16)),cap2:mesh(lathe(drum(.034,.098,.005),32,8)),fore:mesh(lathe([[0,-.02],[.044,-.015],[.052,.03],[.046,.1],[.034,.22],[.031,.29],[0,.29]],34,14)),
   wrist:mesh(lathe(drum(.037,.022,.006),32,10)),palm:mesh(box(.02,.045,.014,.008,40)),finger:mesh(box(.009,.007,.034,.004,60)),
   slab:mesh(box(1.06,1.06,.02,.015,8)),side:mesh(box(1.06,.018,.045,.01,14)),wallA:mesh(box(.035,.505,.11,.012,16)),wallB:mesh(box(.035,.255,.11,.012,16)),
   shell:mesh(lathe([[0,.012],[.05,.012],[.064,.018],[.068,.03],[.066,.052],[.054,.066],[.03,.072],[0,.073]],44,20)),skirt:mesh(lathe(drum(.071,.009,.003),44,20)),eye:mesh(lathe([[0,0],[.022,0],[.024,.004],[.024,.022],[.02,.027],[0,.028]],30,10)),nose:mesh(box(.014,.02,.007,.004,50))};
  buf={a:gl.createVertexArray(),b:gl.createBuffer()};gl.bindVertexArray(buf.a);gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([0,-1,1,-1,0,1,0,1,1,-1,1,1]),gl.STATIC_DRAW);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,2,gl.FLOAT,false,8,0);
  gl.bindBuffer(gl.ARRAY_BUFFER,buf.b);[[1,3,0],[2,3,12],[3,4,24],[4,1,40]].forEach(([l,n,o])=>{gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,n,gl.FLOAT,false,44,o);gl.vertexAttribDivisor(l,1)});gl.bindVertexArray(null)}
 view.addEventListener("webglcontextlost",e=>e.preventDefault());view.addEventListener("webglcontextrestored",()=>{init();wake()});

 const arm=(q,c)=>{const s=mul(T(0,0,.34),mul(Rz(q[0]),Ry(q[1]))),e=mul(s,mul(T(0,0,.5),Ry(q[2]))),x=Rx(Math.PI/2);
  return[["flange",T(0,0,.11),c.body],["turret",mul(T(0,0,.185),Rz(q[0])),c.body],["yoke",mul(T(0,0,.3),Rz(q[0])),c.body],["hub",mul(s,x),c.body],["cap",mul(s,x),c.dark],["upper",s,c.body],["hub2",mul(e,x),c.body],["cap2",mul(e,x),c.dark],["fore",e,c.body],["wrist",mul(e,T(0,0,.31)),c.dark],["palm",mul(e,T(0,0,.345)),c.body],["finger",mul(e,T(0,.034,.388)),c.dark],["finger",mul(e,T(0,-.034,.388)),c.dark]]};
 const bot=(q,a,c)=>{const m=mul(T(q[0],q[1],0),Rz(a));return[["skirt",mul(m,T(0,0,.022)),c.dark],["shell",m,c.body],["eye",mul(m,T(-.008,0,.071)),c.dark],["nose",mul(m,T(.06,0,.045)),c.dark]]};
 const tip=q=>{const a=q[1],b=a+q[2],r=.5*Math.sin(a)+.45*Math.sin(b);return[r*Math.cos(q[0]),r*Math.sin(q[0]),.34+.5*Math.cos(a)+.45*Math.cos(b)]};
 const at=(X,t)=>{const i=clamp(Math.floor(t),0,X.length-1),j=Math.min(i+1,X.length-1),f=t-i;return X[i].map((v,k)=>lerp(v,X[j][k],f))};
 const pt=q=>A.d.world==="arm"?tip(q):[q[0],q[1],.05];
 function heading(X){const o=[];let a=0;X.forEach((p,i)=>{const n=X[Math.min(i+2,X.length-1)],b=X[Math.max(i-1,0)],dx=n[0]-b[0],dy=n[1]-b[1];if(Math.hypot(dx,dy)>.012){let d=Math.atan2(dy,dx)-a;d=((d+Math.PI)%TAU+TAU)%TAU-Math.PI;a+=d*.55}o.push([a])});return o}

 function draw(){const c=PAL[A.blue?"blue":"paper"],d=A.d,armW=d.world==="arm";
  const ep=[A.aim[0]+A.dist*Math.cos(A.pitch)*Math.cos(A.yaw),A.aim[1]+A.dist*Math.cos(A.pitch)*Math.sin(A.yaw),A.aim[2]+A.dist*Math.sin(A.pitch)];
  const pr=persp(.62,W/H,.05,30);pr[9]=d.quiet?0:-.08;const V=mul(pr,look(ep,A.aim));
  gl.viewport(0,0,view.width,view.height);gl.clearColor(0,0,0,0);gl.clearStencil(0);gl.depthMask(true);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT|gl.STENCIL_BUFFER_BIT);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.enable(gl.DEPTH_TEST);
  gl.depthMask(false);gl.useProgram(P.f.p);gl.uniformMatrix4fv(P.f.u.V,false,V);gl.uniformMatrix4fv(P.f.u.M,false,T(0,0,armW?0:-.041));gl.uniform3fv(P.f.u.L,c.floor);gl.uniform4f(P.f.u.K,c.fk[0],c.fk[1],0,armW?2.3:2.9);gl.bindVertexArray(M.floor.a);gl.drawElements(gl.TRIANGLES,M.floor.n,gl.UNSIGNED_SHORT,0);
  const R=d.rounds?d.real[0]:at(d.real,A.t),still=armW?[["plinth",T(0,0,.055),c.pale]]:[["slab",T(0,0,-.02),c.pale],["side",T(0,1.05,.04),c.pale],["side",T(0,-1.05,.04),c.pale],["side",mul(T(1.05,0,.04),Rz(Math.PI/2)),c.pale],["side",mul(T(-1.05,0,.04),Rz(Math.PI/2)),c.pale],["wallA",T(0,-.495,.11),c.pale],["wallB",T(0,.745,.11),c.pale]];
  const live=armW?arm(R,c):bot(R,d.rounds?0:at(A.head,A.t)[0],c);
  gl.useProgram(P.m.p);const u=P.m.u;gl.uniformMatrix4fv(u.V,false,V);gl.uniform3fv(u.E,ep);
  const put=([n,m,col],k,g=0,line)=>{gl.uniformMatrix4fv(u.M,false,m);gl.uniform3fv(u.C,col);gl.uniform3fv(u.L,line||(col===c.pale?c.pline:c.line));gl.uniform4fv(u.K,k);gl.uniform1f(u.G,g);gl.bindVertexArray(M[n].a);gl.drawElements(gl.TRIANGLES,M[n].n,gl.UNSIGNED_SHORT,0)};
  let sten=0;const shadow=(list,z,al)=>{gl.enable(gl.STENCIL_TEST);gl.stencilOp(gl.KEEP,gl.KEEP,gl.REPLACE);for(let i=0;i<7;i++){const a=i/7*TAU,lx=.42+.13*Math.cos(a),ly=-.52+.13*Math.sin(a);gl.stencilFunc(gl.NOTEQUAL,++sten,255);const s=[1,0,0,0,0,1,0,0,-lx/.86,-ly/.86,0,0,lx/.86*z,ly/.86*z,z,1];list.forEach(([n,m])=>put([n,mul(s,m),[0,0,0]],[0,al,0,0],2))}gl.disable(gl.STENCIL_TEST)};
  if(armW)shadow([...still,...live],.002,c.shadow);
  gl.depthMask(true);still.forEach(o=>put(o,[c.pk*(armW?.75:.4),1,A.blue?.35:.9,.12]));
  gl.depthMask(false);if(!armW)shadow([...live,...still.slice(5)],.0012,c.shadow);
  gl.depthMask(true);live.forEach(o=>put(o,[o[2]===c.dark?0:c.lk,1,1,A.blue?0:.12]));
  if(d.ghost&&!d.rounds){const g=at(d.ghost,A.t),gc={body:c.ghost,dark:c.ghost,pale:c.ghost};gl.depthMask(false);(armW?arm(g,gc):bot(g,at(A.ghead,A.t)[0],gc)).forEach(o=>put(o,[1,.62,0,1],1,c.ghost))}
  gl.depthMask(false);lines(V,c)}
 function lines(V,c){const d=A.d,o=[],seg=(a,b,k,al,w)=>o.push(...a,...b,...k,al,w),z=.004;
  const ring=(p,r,k,al,w,n=40,ax=2)=>{let q;for(let i=0;i<=n;i++){const a=i/n*TAU,x=r*Math.cos(a),y=r*Math.sin(a),e=ax===2?[p[0]+x,p[1]+y,p[2]]:ax===1?[p[0]+x,p[1],p[2]+y]:[p[0],p[1]+x,p[2]+y];if(q)seg(q,e,k,al,w);q=e}};
  if(d.goal){const g=d.goal,b=calm?.5:(performance.now()/1700)%1,k=c.goal;ring([g[0],g[1],z],.075,k,.85,2);if(A.play)ring([g[0],g[1],z],.075+b*.09,k,.45*(1-b),1.5);if(d.world==="arm"){ring(g,.05,k,.9,1.8,30,0);ring(g,.05,k,.9,1.8,30,1);ring(g,.05,k,.9,1.8,30,2);for(let i=0;i<g[2]/.05;i++)seg([g[0],g[1],i*.05],[g[0],g[1],Math.min(i*.05+.025,g[2])],k,.45,1.3)}else ring([g[0],g[1],z],.02,k,1,3,14)}
  const trail=(X,k,al,w,dash)=>{const n=Math.min(Math.floor(A.t),X.length-1);let p=pt(X[0]);for(let i=1;i<=n+1;i++){const q=i<=n?pt(X[i]):pt(at(X,A.t));if(!dash||i%2)seg(p,q,k,al*(.25+.75*i/(n+1)),w);p=q}};
  if(d.rounds){const Hn=d.H,r=clamp(Math.floor(A.t/Hn),0,d.rounds.length-1),f=clamp(A.t-r*Hn,0,Hn);[r-1,r].forEach(i=>{if(i<0)return;const L=d.rounds[i],now=i===r,m=now?f:Hn;L.p.forEach((X,j)=>{const best=j===0,q=L.c[j],k=best||q<.25?c.real:c.imag,al=(best?1:q<.25?.5:.13)*(now?1:.25);for(let s=0;s<Math.min(X.length-1,Math.ceil(m));s++){const e=s+1>m?X[s].map((v,h)=>lerp(v,X[s+1][h],m-s)):X[s+1];seg(X[s],e,k,al,best?3.4:1.4)}})})}
  else{if(d.ghost)trail(d.ghost,c.imag,.8,2.2,true);trail(d.real,c.real,1,3)}
  if(!o.length)return;gl.useProgram(P.l.p);gl.uniformMatrix4fv(P.l.u.V,false,V);gl.uniform2f(P.l.u.R,W,H);gl.bindBuffer(gl.ARRAY_BUFFER,buf.b);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(o),gl.DYNAMIC_DRAW);gl.bindVertexArray(buf.a);gl.drawArraysInstanced(gl.TRIANGLES,0,6,o.length/11);gl.bindVertexArray(null)}

 const total=()=>!A.d?0:A.d.rounds?A.d.rounds.length*A.d.H:(A.d.frames||A.d.real).length-1;
 function drawRuler(){const w=ruler.clientWidth,h=58;if(!w)return;if(ruler.width!==Math.round(w*dpr)){ruler.width=Math.round(w*dpr);ruler.height=h*dpr}rc.setTransform(dpr,0,0,dpr,0,0);rc.clearRect(0,0,w,h);const n=total()||1,ink=A.blue?"255,255,255":"0,0,0",x=t=>8+t/n*(w-16),e=A.d.bars,step=n>200?50:n>90?20:10;
  rc.font="10.5px "+getComputedStyle(root).fontFamily;rc.textAlign="center";
  if(e){const m=Math.max(...e,1e-9);for(let i=0;i<e.length;i++){const b=Math.max(1,e[i]/m*18);rc.fillStyle=A.blue?(i<=A.t?"#fff":"rgba(255,255,255,.35)"):(i<=A.t?"#1C3FB4":"rgba(28,63,180,.25)");rc.fillRect(x(i)-1.1,30-b,2.2,b)}}
  for(let i=0;i<=n;i+=n>120?2:1){const m=i%step===0;rc.fillStyle=`rgba(${ink},${m?.6:.24})`;rc.fillRect(x(i)-.5,33,1,m?6:3)}
  rc.fillStyle=`rgba(${ink},.6)`;if(A.d.rounds)A.d.rounds.forEach((_,i)=>rc.fillText("Round "+(i+1),x((i+.5)*A.d.H),51));else for(let i=0;i<=n;i+=step)rc.fillText(+(i*A.d.dt).toFixed(step*A.d.dt<1?1:0)+" s",clamp(x(i),12,w-14),51);
  if(A.d.mark!=null){rc.fillStyle="#F0721B";rc.beginPath();rc.arc(x(A.d.mark),8,3.2,0,TAU);rc.fill()}
  const p=x(A.t);rc.fillStyle=A.blue?"#fff":"#000";rc.beginPath();rc.roundRect(p-1.25,5,2.5,36,2);rc.fill();rc.beginPath();rc.roundRect(p-5,3,10,6,3);rc.fill()}
 function hud(){const el=root.querySelectorAll(".hud b");(A.d.hud||[]).forEach((h,i)=>{if(!el[i])return;const v=h.values[clamp(Math.round(A.d.rounds?Math.floor(A.t/A.d.H):A.t),0,h.values.length-1)],s=typeof v==="number"?v.toFixed(h.digits??2):v;if(el[i].textContent!==s)el[i].textContent=s})}
 function frame2d(){if(!ctx2)return;const f=frames[clamp(Math.round(A.t),0,frames.length-1)];ctx2.setTransform(1,0,0,1,0,0);if(!f||!f.complete||!f.naturalWidth)return;ctx2.clearRect(0,0,img.width,img.height);const lo=84*dpr,s=Math.min(img.width/f.naturalWidth,(img.height-lo)/f.naturalHeight)*.9,w=f.naturalWidth*s,h=f.naturalHeight*s;ctx2.imageSmoothingQuality="high";ctx2.save();ctx2.beginPath();ctx2.roundRect((img.width-w)/2,(img.height-lo-h)/2,w,h,14*dpr);ctx2.clip();ctx2.drawImage(f,(img.width-w)/2,(img.height-lo-h)/2,w,h);ctx2.restore()}
 function size(){dpr=Math.min(devicePixelRatio||1,2);W=root.clientWidth;H=root.clientHeight;for(const c of[view,img])if(c){const w=Math.round(W*dpr),h=Math.round(H*dpr);if(c.width!==w||c.height!==h){c.width=w;c.height=h}}wake()}
 function tick(now){raf=0;if(!root.isConnected||!A.d)return;const dt=Math.min((now-(last||now))/1000,.05);last=now;const n=total();let go=false;
  if(A.play){A.t+=dt*A.speed*(A.d.rate||14);if(A.t>=n){if(A.d.loop)A.t=0;else{A.t=n;A.play=false;icon()}}go=true}
  if(!A.touched&&A.d.spin&&!calm){A.yaw+=dt*.07;go=true}
  if(Math.abs(A.vy)+Math.abs(A.vp)>1e-4){A.yaw+=A.vy;A.pitch=clamp(A.pitch+A.vp,.03,1.45);A.vy*=.9;A.vp*=.9;go=true}
  if((A.dirty||go)&&W&&H){A.dirty=false;if(A.d.frames)frame2d();else if(gl)draw();if(n&&!A.d.quiet)drawRuler();hud()}
  if(go&&visible)raf=requestAnimationFrame(tick);else last=0}
 function home(){const a=A.d&&A.d.world==="arm";A.yaw=a?-.72:-1.2;A.pitch=a?.27:.86;A.dist=(a?2.75:3.95)*(W&&W/H<1.25?1.25:1)*((A.d&&A.d.zoom)||1);A.aim=a?[0,0,.4]:[0,0,0];A.vy=A.vp=0}
 let drag=null;const touch=new Map(),gap=()=>{const p=[...touch.values()];return Math.hypot(p[0][0]-p[1][0],p[0][1]-p[1][1])};
 view.addEventListener("pointerdown",e=>{view.setPointerCapture(e.pointerId);touch.set(e.pointerId,[e.clientX,e.clientY]);A.touched=true;drag=[e.clientX,e.clientY];root.focus({preventScroll:true})});
 view.addEventListener("pointermove",e=>{if(!drag||!touch.has(e.pointerId))return;if(touch.size===2){const o=gap();touch.set(e.pointerId,[e.clientX,e.clientY]);A.dist=clamp(A.dist*o/(gap()||1),1.1,7);return wake()}touch.set(e.pointerId,[e.clientX,e.clientY]);A.vy=-(e.clientX-drag[0])*.0034;A.vp=(e.clientY-drag[1])*.0028;drag=[e.clientX,e.clientY];wake()});
 const up=e=>{touch.delete(e.pointerId);if(!touch.size)drag=null};view.addEventListener("pointerup",up);view.addEventListener("pointercancel",up);view.addEventListener("dblclick",()=>{home();wake()});
 view.addEventListener("wheel",e=>{if(!e.ctrlKey&&root.getRootNode().activeElement!==root)return;e.preventDefault();A.touched=true;A.dist=clamp(A.dist*Math.exp(e.deltaY*.0012),1.1,7);wake()},{passive:false});
 const toggle=()=>{if(!A.play&&A.t>=total()-.01)A.t=0;A.play=!A.play;icon();wake()},seek=t=>{A.play=false;icon();A.t=clamp(t,0,total());wake()};
 $(".play").onclick=toggle;$(".home").onclick=()=>{home();wake()};$(".paper").onclick=()=>{A.blue=!A.blue;root.classList.toggle("blue",A.blue);wake()};$(".full").onclick=()=>document.fullscreenElement?document.exitFullscreen():root.requestFullscreen?.();
 root.querySelectorAll(".sp button").forEach(b=>b.onclick=()=>{A.speed=+b.dataset.s;root.querySelectorAll(".sp button").forEach(x=>x.classList.toggle("on",x===b));wake()});
 let sc=false;const scrub=e=>{const r=ruler.getBoundingClientRect();seek((e.clientX-r.left-8)/(r.width-16)*total())};
 ruler.addEventListener("pointerdown",e=>{ruler.setPointerCapture(e.pointerId);sc=true;scrub(e)});ruler.addEventListener("pointermove",e=>sc&&scrub(e));ruler.addEventListener("pointerup",()=>sc=false);ruler.addEventListener("pointercancel",()=>sc=false);
 root.addEventListener("keydown",e=>{if(e.target.tagName==="BUTTON"&&e.key===" ")return;if(e.key===" ")toggle();else if(e.key==="ArrowRight")seek(Math.round(A.t)+1);else if(e.key==="ArrowLeft")seek(Math.round(A.t)-1);else return;e.preventDefault();e.stopPropagation()});
 new ResizeObserver(size).observe(root);new IntersectionObserver(e=>{visible=e[0].isIntersecting;if(visible)wake()}).observe(root);
 init();icon();
 return{update(d){const fresh=d.id!==A.id,world=d.world!==(A.d&&A.d.world);A.d=d;root.style.height=d.height+"px";
   if(fresh){A.id=d.id;A.t=0;A.play=!!d.autoplay&&!calm;if(d.real&&!d.frames){A.head=heading(d.real);A.ghead=d.ghost?heading(d.ghost):null}if(calm&&d.autoplay)A.t=total();
    root.classList.toggle("off",!total()||!!d.quiet);if(d.surface){A.blue=d.surface==="blue";root.classList.toggle("blue",A.blue)}
    $(".keys").replaceChildren(...(d.keys||[]).map(([t,g])=>{const s=document.createElement("span");s.className="k"+(g?" g":"");s.append(document.createElement("i"),t);return s}));
    $(".hud").replaceChildren(...(d.hud||[]).map(h=>{const e=document.createElement("div"),l=document.createElement("span"),b=document.createElement("b"),s=document.createElement("sup");l.textContent=h.label;s.textContent=h.unit||"";e.append(l,b,s);return e}));
    if(d.frames){if(!img){img=document.createElement("canvas");img.className="v";img.style.pointerEvents="none";view.after(img);ctx2=img.getContext("2d")}img.style.display="";view.style.visibility="hidden";frames=d.frames.map(s=>{const i=new Image();i.onload=wake;i.src=s;return i})}else{view.style.visibility="";if(img)img.style.display="none"}}
   size();if(world)home();icon();wake()}}}
export default function({data,parentElement}){const root=parentElement.querySelector(".s");if(!root||!data)return;if(!root.__pj)root.__pj=create(root);root.__pj.update(data)}
"""

CHART_CSS = """
:host{display:block}*{box-sizing:border-box}.c{position:relative;font-family:FONT;color:#000}
.h{display:flex;justify-content:space-between;align-items:center;gap:10px;min-height:26px;flex-wrap:wrap}
.lg{display:flex;gap:4px;flex-wrap:wrap}.lg button{display:inline-flex;gap:6px;align-items:center;max-width:230px}.lg button span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.lg i{width:12px;height:3px;border-radius:3px;flex:none}.lg .off{opacity:.35}[hidden]{display:none!important}
button{font:500 12px FONT;border:0;background:transparent;border-radius:8px;height:26px;padding:0 8px;color:#222;cursor:pointer;transition:background .15s}button:hover{background:rgba(0,0,0,.06)}button.on{background:#000;color:#fff}
button:focus-visible,input:focus-visible{outline:3px solid rgba(28,63,180,.4)}
.ct{display:flex;align-items:center;gap:6px;font-size:12px;color:rgba(0,0,0,.58)}.ct label{display:flex;align-items:center;gap:6px}.ct input{width:76px;accent-color:#1C3FB4}
canvas{display:block;width:100%;cursor:crosshair;touch-action:pan-y}
.tip{position:absolute;pointer-events:none;opacity:0;transition:opacity .12s;background:rgba(255,255,255,.86);backdrop-filter:blur(16px) saturate(170%);-webkit-backdrop-filter:blur(16px) saturate(170%);border:1px solid rgba(0,0,0,.08);border-radius:11px;padding:7px 10px;font-size:12px;box-shadow:0 10px 26px -10px rgba(0,0,0,.28);white-space:nowrap;top:0;left:0}
.tip div{display:flex;gap:8px;align-items:center;font-variant-numeric:tabular-nums}.tip div b{margin-left:auto;padding-left:14px;font-weight:600}.tip i{width:7px;height:7px;border-radius:50%}.tip em{font-style:normal;color:rgba(0,0,0,.55)}
""".replace("FONT", FONT)

CHART_HTML = """<div class="c"><div class="h"><div class="lg"></div><div class="ct"><button class="rs" hidden>Reset zoom</button><label class="sl">Smooth <input type="range" min="0" max="0.97" step="0.01" value="0" aria-label="Smoothing"></label><button class="lo" aria-pressed="false">Log</button></div></div><canvas></canvas><div class="tip"></div></div>"""

CHART_JS = r"""
const COL=["#1C3FB4","#000000","#7D98EA","#A39E90","#0E1F5C","#C9C4B6"], clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const fmt=v=>{if(v==null||!isFinite(v))return"–";const a=Math.abs(v);if(a===0)return"0";if(a<1e-3||a>=1e6)return v.toExponential(1).replace("e+","e");return a>=1000?Math.round(v).toLocaleString("en-US"):a>=100?v.toFixed(0):a>=10?+v.toFixed(1)+"":a>=1?+v.toFixed(2)+"":+v.toFixed(4)+""};
function ticks(a,b,n){const r=b-a||1,p=10**Math.floor(Math.log10(r/n)),e=r/n/p,s=p*(e>5?10:e>2?5:e>1?2:1),o=[];for(let v=Math.ceil(a/s-1e-9)*s;v<=b+s*1e-6;v+=s)o.push(Math.abs(v)<s*1e-9?0:v);return o}
function create(root){const cv=root.querySelector("canvas"),g=cv.getContext("2d"),tip=root.querySelector(".tip"),lg=root.querySelector(".lg"),rs=root.querySelector(".rs"),lo=root.querySelector(".lo"),calm=matchMedia("(prefers-reduced-motion: reduce)").matches;
 const A={sm:0,log:false,off:new Set(),zoom:null,hov:null,drag:null,dom:null,rev:0};let raf=0,W=0,dpr=1;const L=48,R=10,T=10,B=24;
 const wake=()=>{if(!raf)raf=requestAnimationFrame(draw)};
 const smooth=(y,k)=>{if(!k)return y;let m=0,w=0;return y.map(v=>{if(v==null)return v;m=m*k+(1-k)*v;w=w*k+(1-k);return m/w})};
 const color=(s,i)=>s.color||COL[i%COL.length];
 function draw(){raf=0;const d=A.d;if(!d||!root.isConnected)return;W=root.clientWidth;const H=d.height;if(!W)return;dpr=Math.min(devicePixelRatio||1,2);if(cv.width!==Math.round(W*dpr)||cv.height!==Math.round(H*dpr)){cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr);cv.style.height=H+"px"}
  g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,W,H);const on=d.series.map((s,i)=>({...s,i,ys:smooth(s.y,s.dash?0:A.sm)})).filter(s=>!A.off.has(s.name)&&s.x.length);
  let x0=Infinity,x1=-Infinity,lo=Infinity,hi=-Infinity;if(A.zoom)[x0,x1]=A.zoom;else d.series.forEach(s=>s.x.forEach(v=>{x0=Math.min(x0,v);x1=Math.max(x1,v)}));if(!isFinite(x0)){x0=0;x1=1}
  on.forEach(s=>s.ys.forEach((v,k)=>{if(v==null||s.x[k]<x0||s.x[k]>x1||(A.log&&v<=0))return;lo=Math.min(lo,v);hi=Math.max(hi,v)}));
  if(!isFinite(lo)){lo=A.log?.1:0;hi=1}const F=A.log?Math.log10:v=>v,U=A.log?v=>10**v:v=>v,base=d.zero&&!A.log&&lo>=0;lo=F(lo);hi=F(hi);if(base)lo=0;const pad=(hi-lo||Math.abs(hi)*.2||1)*.08,want=[x0,x1===x0?x0+1:x1,base?0:lo-pad,hi+pad];
  if(!A.dom||calm||A.log!==A.pl)A.dom=want.slice();A.pl=A.log;let mv=false;const span=[want[1]-want[0],want[3]-want[2]];A.dom=A.dom.map((v,k)=>{const e=want[k]-v;if(Math.abs(e)>span[k>>1]*.0015){mv=true;return v+e*.24}return want[k]});
  if(A.rev<1){A.rev=calm?1:Math.min(1,A.rev+.045);mv=mv||A.rev<1}
  const[a,b,c,e]=A.dom,X=v=>L+(v-a)/(b-a)*(W-L-R),Y=v=>H-B-(F(v)-c)/(e-c)*(H-B-T);A.inv=p=>a+(p-L)/(W-L-R)*(b-a);
  g.font="11px "+getComputedStyle(root).fontFamily;g.textBaseline="middle";g.textAlign="right";
  let ty=ticks(c,e,4);if(A.log&&e-c>1.2)ty=ticks(c,e,Math.min(6,Math.ceil(e-c))).filter(v=>Math.abs(v-Math.round(v))<1e-6);ty.forEach(v=>{const y=H-B-(v-c)/(e-c)*(H-B-T);g.fillStyle="rgba(0,0,0,.075)";g.fillRect(L,Math.round(y),W-L-R,1);g.fillStyle="rgba(0,0,0,.56)";g.fillText(fmt(U(v)),L-8,y)});
  g.textBaseline="alphabetic";g.textAlign="center";ticks(a,b,Math.max(3,W/110)).forEach(v=>{const x=X(v);if(x>L-2&&x<W-R+2){g.fillStyle="rgba(0,0,0,.24)";g.fillRect(x-.5,H-B+3,1,4);g.fillStyle="rgba(0,0,0,.56)";g.fillText(fmt(v),clamp(x,L+8,W-R-12),H-4)}});
  (d.marks||[]).forEach(m=>{const x=X(m.x),r=x>W-90;g.strokeStyle="rgba(240,114,27,.7)";g.lineWidth=1;g.setLineDash([3,3]);g.beginPath();g.moveTo(x,T);g.lineTo(x,H-B);g.stroke();g.setLineDash([]);g.fillStyle="#A94A0A";g.textAlign=r?"right":"left";g.fillText(m.label,x+(r?-6:6),T+9)});
  g.save();g.beginPath();g.rect(L,0,(W-L-R)*(1-(1-A.rev)**3)+2,H-B+2);g.clip();g.lineJoin="round";g.lineCap="round";
  const path=(s,y)=>{g.beginPath();let up=true;s.x.forEach((x,k)=>{const v=y[k];if(v==null||(A.log&&v<=0)){up=true;return}up?g.moveTo(X(x),Y(v)):g.lineTo(X(x),Y(v));up=false})};
  on.slice().reverse().forEach(s=>{const k=color(s,s.i);if(A.sm&&!s.dash){g.strokeStyle=k;g.globalAlpha=.16;g.lineWidth=1.2;path(s,s.y);g.stroke();g.globalAlpha=1}
   if(s.i===0&&on.length<=2&&!A.log&&s.x.length>1){path(s,s.ys);g.lineTo(X(s.x[s.x.length-1]),H-B);g.lineTo(X(s.x[0]),H-B);const f=g.createLinearGradient(0,T,0,H-B);f.addColorStop(0,"rgba(28,63,180,.13)");f.addColorStop(1,"rgba(28,63,180,0)");g.fillStyle=f;g.fill()}
   path(s,s.ys);g.strokeStyle=k;g.lineWidth=s.dash?1.6:2;g.setLineDash(s.dash?[5,4]:[]);g.stroke();g.setLineDash([]);
   if(s.x.length<26&&!s.dash){g.fillStyle=k;s.x.forEach((x,j)=>{if(s.ys[j]!=null&&!(A.log&&s.ys[j]<=0)){g.beginPath();g.arc(X(x),Y(s.ys[j]),2.6,0,7);g.fill()}})}});g.restore();
  if(d.live&&on[0]&&!A.zoom){const s=on[0],j=s.x.length-1,p=X(s.x[j]),q=Y(s.ys[j]),w=(performance.now()/1500)%1;g.fillStyle=`rgba(28,63,180,${.3*(1-w)})`;g.beginPath();g.arc(p,q,4+w*9,0,7);g.fill();g.fillStyle="#1C3FB4";g.beginPath();g.arc(p,q,3.6,0,7);g.fill();if(!calm)mv=true}
  if(A.drag){g.fillStyle="rgba(28,63,180,.1)";g.fillRect(A.drag[0],T,A.drag[1]-A.drag[0],H-B-T)}
  if(A.hov!=null&&on.length){const xv=A.inv(A.hov),rows=[];let bx=null;on.forEach(s=>{let l=0,h=s.x.length-1;while(l<h){const m=(l+h)>>1;s.x[m]<xv?l=m+1:h=m}if(l&&Math.abs(s.x[l-1]-xv)<Math.abs(s.x[l]-xv))l--;const v=s.ys[l];if(v==null||s.x[l]<a||s.x[l]>b)return;if(bx==null||Math.abs(s.x[l]-xv)<Math.abs(bx-xv))bx=s.x[l];rows.push([s,s.x[l],v])});
   if(bx!=null){const px=X(bx);g.fillStyle="rgba(0,0,0,.28)";g.fillRect(px-.5,T,1,H-B-T);rows.forEach(([s,x,v])=>{if(A.log&&v<=0)return;g.fillStyle="#fff";g.beginPath();g.arc(X(x),Y(v),5,0,7);g.fill();g.fillStyle=color(s,s.i);g.beginPath();g.arc(X(x),Y(v),3.4,0,7);g.fill()});
    tip.replaceChildren();const h=document.createElement("em");h.textContent=(d.xlabel||"Step")+" "+fmt(bx);tip.append(h);rows.slice(0,8).forEach(([s,,v])=>{const r=document.createElement("div"),i=document.createElement("i"),t=document.createElement("span"),n=document.createElement("b");i.style.background=color(s,s.i);t.textContent=s.name;n.textContent=fmt(v)+(d.unit?" "+d.unit:"");r.append(i,t,n);tip.append(r)});
    const tw=tip.offsetWidth;tip.style.transform=`translate(${clamp(px+14+tw>W?px-tw-14:px+14,0,Math.max(0,W-tw))}px,${cv.offsetTop+8}px)`;tip.style.opacity=1}}else tip.style.opacity=0;
  if(mv)wake()}
 const pos=e=>e.clientX-cv.getBoundingClientRect().left;
 cv.addEventListener("pointermove",e=>{A.hov=pos(e);if(A.start!=null){const a=clamp(A.start,L,W-R),b=clamp(A.hov,L,W-R);A.drag=Math.abs(b-a)>5?[Math.min(a,b),Math.max(a,b)]:null}wake()});cv.addEventListener("pointerleave",()=>{A.hov=null;wake()});
 cv.addEventListener("pointerdown",e=>{if(e.pointerType==="touch")return;cv.setPointerCapture(e.pointerId);A.start=pos(e)});
 cv.addEventListener("pointerup",()=>{if(A.drag){A.zoom=[A.inv(A.drag[0]),A.inv(A.drag[1])];rs.hidden=false}A.start=A.drag=null;wake()});
 const reset=()=>{A.zoom=null;rs.hidden=true;wake()};cv.addEventListener("dblclick",reset);rs.onclick=reset;
 root.querySelector("input").oninput=e=>{A.sm=+e.target.value;wake()};lo.onclick=()=>{A.log=!A.log;lo.classList.toggle("on",A.log);lo.setAttribute("aria-pressed",A.log);wake()};
 new ResizeObserver(wake).observe(root);
 return{update(d){const key=d.series.map(s=>s.name).join("|");if(A.d&&A.key!==key){A.rev=0;A.zoom=null;A.dom=null;rs.hidden=true;A.off.clear()}A.d=d;A.key=key;root.querySelector(".sl").hidden=!!d.plain;lo.hidden=!!d.plain;cv.setAttribute("role","img");cv.setAttribute("aria-label","Chart of "+d.series.map(s=>s.name).join(", "));
  lg.replaceChildren(...d.series.map((s,i)=>{const b=document.createElement("button"),k=document.createElement("i"),t=document.createElement("span"),mark=()=>b.className=A.off.has(s.name)?"off":"";k.style.background=s.dash?`repeating-linear-gradient(90deg,${color(s,i)} 0 4px,transparent 4px 6px)`:color(s,i);t.textContent=s.name;b.append(k,t);b.title="Show or hide";mark();b.onclick=()=>{A.off.has(s.name)?A.off.delete(s.name):A.off.add(s.name);mark();wake()};return b}));wake()}}}
export default function({data,parentElement}){const root=parentElement.querySelector(".c");if(!root||!data)return;if(!root.__pj)root.__pj=create(root);root.__pj.update(data)}
"""

LENS_CSS = """
:host{display:block}*{box-sizing:border-box}.l{font-family:FONT;color:#000}
.tabs{display:inline-flex;gap:2px;background:rgba(0,0,0,.055);padding:3px;border-radius:11px;flex-wrap:wrap;margin-bottom:14px}
button{font:500 12.5px FONT;border:0;background:transparent;border-radius:8px;height:27px;padding:0 12px;cursor:pointer;color:#222;transition:background .16s}button.on{background:#fff;box-shadow:0 1px 3px rgba(0,0,0,.16)}button:focus-visible{outline:3px solid rgba(28,63,180,.4)}
.g{display:grid;grid-template-columns:1fr 1fr;gap:16px}canvas{width:100%;aspect-ratio:1;border-radius:16px;display:block;cursor:crosshair;border:1px solid rgba(0,0,0,.08);background:#fff}
p{margin:0 0 7px;font-size:12px;color:rgba(0,0,0,.58)}.n{margin:12px 0 0;font-size:13px;color:rgba(0,0,0,.64);line-height:1.45}
""".replace("FONT", FONT)
LENS_HTML = """<div class="l"><div class="tabs"></div><div class="g"><div><p>What the model sees</p><canvas></canvas></div><div><p class="w"></p><canvas></canvas></div></div><p class="n"></p></div>"""
LENS_JS = r"""
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)), mix=(a,b,t)=>a+(b-a)*t;
const ramp=v=>{const S=[[251,250,246],[150,172,240],[28,63,180],[4,8,32]],t=Math.min(v,.9999)*3,i=Math.floor(t);return S[i].map((c,k)=>Math.round(mix(c,S[i+1][k],t-i)))};
function create(root){const[cv,hv]=root.querySelectorAll("canvas"),tabs=root.querySelector(".tabs"),A={tab:0,at:null,cur:null};let raf=0;const im=new Image();
 const wake=()=>{if(!raf)raf=requestAnimationFrame(draw)};im.onload=wake;
 function draw(){raf=0;const d=A.d;if(!d||!root.isConnected)return;const N=d.rows*d.cols,l=d.layers[A.tab],at=Math.min(A.at??d.focus,N-1),dpr=Math.min(devicePixelRatio||1,2);
  for(const c of[cv,hv]){const w=Math.round(c.clientWidth*dpr);if(c.width!==w)c.width=c.height=w}const s=cv.width,q=s/d.cols,h=s/d.rows,g=cv.getContext("2d"),k=hv.getContext("2d");
  g.imageSmoothingEnabled=im.naturalWidth>160;if(im.complete&&im.naturalWidth)g.drawImage(im,0,0,s,s);
  const x=at%d.cols,y=Math.floor(at/d.cols);let mv=false;
  if(l.kind==="rgb"){for(let i=0;i<N;i++){k.fillStyle=`rgb(${l.b[i*3]},${l.b[i*3+1]},${l.b[i*3+2]})`;k.fillRect(i%d.cols*q,Math.floor(i/d.cols)*h,q+1,h+1)}A.cur=null}
  else{const o=l.kind==="pair"?at*N:0;if(!A.cur||A.cur.length!==N)A.cur=Float32Array.from({length:N},(_,i)=>l.b[o+i]/255);for(let i=0;i<N;i++){const w=l.b[o+i]/255,e=w-A.cur[i];if(Math.abs(e)>.004){A.cur[i]+=e*.32;mv=true}else A.cur[i]=w;k.fillStyle=`rgb(${ramp(A.cur[i])})`;k.fillRect(i%d.cols*q,Math.floor(i/d.cols)*h,q+1,h+1)}}
  for(const c of[g,k]){c.lineWidth=4*dpr;c.strokeStyle="#fff";c.strokeRect(x*q,y*h,q,h);c.lineWidth=2*dpr;c.strokeStyle="#1C3FB4";c.strokeRect(x*q,y*h,q,h)}
  if(mv)wake()}
 const move=e=>{const r=e.currentTarget.getBoundingClientRect(),d=A.d,x=Math.min(d.cols-1,Math.max(0,Math.floor((e.clientX-r.left)/r.width*d.cols))),y=Math.min(d.rows-1,Math.max(0,Math.floor((e.clientY-r.top)/r.height*d.rows)));A.at=y*d.cols+x;wake()};
 for(const c of[cv,hv]){c.addEventListener("pointermove",move);c.addEventListener("pointerdown",move)}new ResizeObserver(wake).observe(root);
 const show=()=>{const l=A.d.layers[A.tab];root.querySelector(".w").textContent=l.title;root.querySelector(".n").textContent=l.note;tabs.querySelectorAll("button").forEach((b,i)=>b.className=i===A.tab?"on":"");wake()};
 return{update(d){d={...d,layers:d.layers.map(l=>({...l,b:bytes(l.data)}))};A.d=d;if(A.tab>=d.layers.length)A.tab=0;if(im.src!==d.image)im.src=d.image;tabs.replaceChildren(...d.layers.map((l,i)=>{const b=document.createElement("button");b.textContent=l.name;b.onclick=()=>{A.tab=i;show()};return b}));show()}}}
export default function({data,parentElement}){const root=parentElement.querySelector(".l");if(!root||!data)return;if(!root.__pj)root.__pj=create(root);root.__pj.update(data)}
"""

_scene = st.components.v2.component("pj_scene", html=SCENE_HTML, css=SCENE_CSS, js=SCENE_JS)
_chart = st.components.v2.component("pj_chart", html=CHART_HTML, css=CHART_CSS, js=CHART_JS)
_lens = st.components.v2.component("pj_lens", html=LENS_HTML, css=LENS_CSS, js=LENS_JS)


# ══════════════════════════════════════════════════════════════════════════════
# 5. Small building blocks
# ══════════════════════════════════════════════════════════════════════════════

RUNS = Path(os.environ.get("PYJEPA_RUNS") or "runs").expanduser().resolve()
HERE = Path(__file__).resolve()
KINDS = {
    "lewm": "World model",
    "lejepa": "Image model",
    "ijepa": "Masked image model",
    "vjepa": "Video model",
    "temporal": "Time series",
}
STATES = {
    "running": ("live", "Training"),
    "done": ("ok", "Finished"),
    "stopped": ("", "Stopped"),
    "failed": ("warn", "Failed"),
    "interrupted": ("warn", "Interrupted"),
}


def esc(value):
    return html.escape(str(value))


def num(v, unit=""):
    """Short numbers people can read."""
    if v is None or not np.isfinite(v):
        return "–"
    a = abs(v)
    if a >= 1e6:
        s = f"{v / 1e6:.1f}M"
    elif a >= 1e4:
        s = f"{v / 1e3:.0f}k"
    elif a >= 100 or float(v).is_integer():
        s = f"{v:,.0f}"
    elif a >= 1:
        s = f"{v:.2f}"
    elif a >= 1e-3 or a == 0:
        s = f"{v:.3f}"
    else:
        s = f"{v:.0e}"
    return s + unit


def clock(seconds):
    seconds = max(0, int(seconds))
    if seconds < 3600:
        return f"{seconds // 60}:{seconds % 60:02d}"
    return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"


def ago(t):
    d = time.time() - t
    for size, word in ((86400, "d"), (3600, "h"), (60, "min")):
        if d >= size:
            return f"{int(d // size)} {word} ago"
    return "just now"


def have(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def title(name, text):
    st.html(f'<div class="pg"><h1>{esc(name)}</h1><p>{esc(text)}</p></div>')


def card(key, name=None, note="", **options):
    box = st.container(key=f"card_{key}", **options)
    if name:
        box.html(f'<p class="t">{esc(name)}<small>{esc(note)}</small></p>')
    return box


def dot(kind):
    return f'<span class="dot {kind}"></span>'


def stat(label, value, unit="", note="", mark=None):
    lead = dot(mark) if mark is not None else ""
    tail = f'<div class="n">{esc(note)}</div>' if note else ""
    return f'<div class="st"><div class="l">{lead}{esc(label)}</div><div class="v">{esc(value)}<sup>{esc(unit)}</sup></div>{tail}</div>'


def row(*stats, blue=False):
    return f'<div class="row{" on-blue" * blue}">{"".join(stats)}</div>'


def pairs(items):
    return '<div class="kv">' + "".join(f"<span>{esc(k)}</span><b>{esc(v)}</b>" for k, v in items) + "</div>"


def table(head, rows):
    """Cells are escaped unless they come in as ('html', markup)."""
    cell = lambda c: c[1] if isinstance(c, tuple) else esc(c)  # noqa: E731
    body = "".join("<tr>" + "".join(f"<td>{cell(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="tb"><tr>{"".join(f"<th>{esc(h)}</th>" for h in head)}</tr>{body}</table></div>'


def verdict(kind, head, text):
    return f'<div class="verdict">{dot(kind)}<div><b>{esc(head)}</b><p>{esc(text)}</p></div></div>'


def empty(head, text):
    st.html(f'<div class="empty"><b>{esc(head)}</b><p>{esc(text)}</p></div>')


def clean(values):
    return [None if v is None or not np.isfinite(v) else float(f"{v:.5g}") for v in values]


def thin(x, y, n=1200):
    """Keep the lowest and highest value of every bucket, so spikes stay visible."""
    if len(x) <= n:
        return list(x), clean(y)
    x, y = np.asarray(x), np.asarray(y, float)
    keep = {0, len(x) - 1}
    for part in np.array_split(np.arange(len(x)), n // 2):
        v = np.where(np.isfinite(y[part]), y[part], 0)
        keep |= {int(part[v.argmin()]), int(part[v.argmax()])}
    keep = sorted(keep)
    return x[keep].tolist(), clean(y[keep])


def chart(key, series, height=240, **options):
    """series: [(name, x, y, options)]. Options go to the component."""
    rows = []
    for name, x, y, *more in series:
        x, y = thin(x, y)
        rows.append({"name": name, "x": x, "y": y, **(more[0] if more else {})})
    _chart(key=key, data={"series": rows, "height": height, **options})


def scene(key, **data):
    def tidy(v):
        if isinstance(v, np.ndarray):
            return np.round(v.astype(float), 4).tolist()
        return (
            [tidy(i) for i in v]
            if isinstance(v, (list, tuple))
            else {k: tidy(i) for k, i in v.items()}
            if isinstance(v, dict)
            else v
        )

    data = tidy(data)
    data.setdefault("dt", 0.1)
    data["id"] = hashlib.md5(json.dumps(data, default=str).encode()).hexdigest()
    _scene(key=key, data=data)


def picture(pixels, size=None, kind="PNG"):
    """uint8 (3, H, W) or (H, W, 3) to a data URL."""
    from PIL import Image

    x = np.asarray(pixels)
    image = Image.fromarray(x.transpose(1, 2, 0) if x.shape[0] == 3 else x)
    if size:
        image = image.resize((size, size), Image.Resampling.NEAREST)
    out = io.BytesIO()
    image.save(out, kind, quality=82)
    return f"data:image/{kind.lower()};base64,{base64.b64encode(out.getvalue()).decode()}"


def code64(x):
    return base64.b64encode(np.ascontiguousarray(np.clip(x, 0, 255).astype(np.uint8)).tobytes()).decode()


def go(page):
    st.switch_page(PAGES[page])


def download(label, name, arrays, key):
    """One button for NumPy and one for MATLAB."""
    with st.container(horizontal=True, key=f"dl_{key}"):
        out = io.BytesIO()
        np.savez_compressed(out, **arrays)
        st.download_button(
            f"{label} .npz", out.getvalue(), f"{name}.npz", key=f"{key}_npz", on_click="ignore"
        )
        if have("scipy"):
            from pyjepa.io import save_mat

            out = io.BytesIO()
            save_mat(out, arrays)
            st.download_button(
                "MATLAB .mat", out.getvalue(), f"{name}.mat", key=f"{key}_mat", on_click="ignore"
            )


# ══════════════════════════════════════════════════════════════════════════════
# 6. Runs. Plain files, read a little at a time
# ══════════════════════════════════════════════════════════════════════════════


class Metrics:
    """Reads only what was added to metrics.jsonl since the last look."""

    def __init__(self, path):
        self.path, self.lock = Path(path), threading.Lock()
        self.clear()

    def clear(self):
        self.offset, self.data, self.epoch, self.step = 0, {}, 0, 0

    def refresh(self):
        with self.lock:
            if not self.path.exists():
                return self
            size = self.path.stat().st_size
            if size < self.offset:
                self.clear()
            if size == self.offset:
                return self
            with self.path.open("rb") as f:
                f.seek(self.offset)
                block = f.read()
            block = block[: block.rfind(b"\n") + 1]
            self.offset += len(block)
            for line in block.splitlines():
                try:
                    r = json.loads(line)
                    if isinstance(r["value"], str):
                        continue
                    x, y = self.data.setdefault((r["split"], r["name"]), ([], []))
                    x.append(r["step"])
                    y.append(float("nan") if r["value"] is None else float(r["value"]))
                    self.epoch, self.step = r["epoch"], r["step"]
                except (ValueError, KeyError, TypeError):
                    continue
        return self

    def get(self, split, *names):
        """The first of these names that exists, as (x, y)."""
        for name in names:
            if (split, name) in self.data:
                x, y = self.data[split, name]
                n = min(len(x), len(y))
                return x[:n], y[:n]
        return [], []

    def last(self, split, *names):
        y = self.get(split, *names)[1]
        return y[-1] if y else None

    def names(self, split):
        return [n for s, n in list(self.data) if s == split]


@st.cache_resource(max_entries=64, show_spinner=False)
def metrics_of(path):
    return Metrics(Path(path) / "metrics.jsonl")


@st.cache_data(max_entries=256, show_spinner=False)
def read_config(path, stamp):
    try:
        import yaml

        return yaml.safe_load(Path(path).read_text(encoding="utf8")) or {}
    except Exception:
        return {}


class Run:
    def __init__(self, path):
        self.path, self.name = path, path.name
        try:
            self.info = json.loads((path / "studio.json").read_text(encoding="utf8"))
        except (OSError, ValueError):
            self.info = {}
        config = path / "config.yaml"
        self.config = read_config(str(config), config.stat().st_mtime) if config.exists() else {}
        self.spec = self.info.get("spec", {})
        self.kind = self.spec.get("kind") or (self.config.get("model") or {}).get("name", "")
        log = path / "metrics.jsonl"
        self.changed = log.stat().st_mtime if log.exists() else path.stat().st_mtime
        self.created = self.info.get("created") or path.stat().st_ctime
        self.state = self._state()

    def _state(self):
        now, alive = time.time(), self.path / "alive"
        try:
            beating = now - alive.stat().st_mtime < 15
        except OSError:
            beating = False
        if self.info:
            state = self.info.get("state", "done")
            if state != "running":
                return state
            return "running" if beating or now - self.info.get("created", 0) < 60 else "interrupted"
        if self.metrics.epoch >= (self.config.get("training", {}).get("epochs") or float("inf")):
            return "done"
        return "running" if now - self.changed < 30 else "done"

    @property
    def metrics(self):
        return metrics_of(str(self.path)).refresh()

    @property
    def total(self):
        if self.info.get("steps"):
            return self.info["steps"]
        epochs, m = (self.config.get("training") or {}).get("epochs"), self.metrics
        return int(m.step / m.epoch * epochs) if epochs and m.epoch else 0

    @property
    def weights(self):
        for name in (
            "checkpoints/best.pt",
            "ckpt-best.pt",
            "checkpoints/last.pt",
            "ckpt-latest.pt",
            "model.safetensors",
        ):
            if (self.path / name).exists():
                return self.path / name
        return None

    @property
    def badge(self):
        kind, word = STATES.get(self.state, ("", self.state))
        return f'<span class="chip">{dot(kind)}{esc(word)}</span>'


def is_run(p):
    return p.is_dir() and any((p / f).exists() for f in ("metrics.jsonl", "studio.json"))


def runs():
    """Newest first. Looks in the folder and one level below."""
    if not RUNS.is_dir():
        return []
    if is_run(RUNS):
        return [Run(RUNS)]
    found = []
    for p in RUNS.iterdir():
        if is_run(p):
            found.append(Run(p))
        elif p.is_dir() and not p.name.startswith("."):
            found += [Run(q) for q in p.iterdir() if is_run(q)]
    return sorted(found, key=lambda r: r.created, reverse=True)


def pick(found, key, label="Run"):
    """One shared selection for every page."""
    if not found:
        return None
    names = [r.name for r in found]
    now = st.session_state.get("_run")
    name = st.selectbox(
        label,
        names,
        index=names.index(now) if now in names else 0,
        key=f"pick_{key}_{st.session_state.get('_picks', 0)}",
        label_visibility="collapsed",
    )
    st.session_state["_run"] = name
    return found[names.index(name)]


def choose(name):
    """Select a run from code. A new widget key makes the menu follow."""
    st.session_state["_run"] = name
    st.session_state["_picks"] = st.session_state.get("_picks", 0) + 1


def start_run(name, spec):
    name = re.sub(r"[^\w.-]+", "-", name.strip()).strip(".-")[:60] or "run"
    folder, n = RUNS / name, 2
    while folder.exists():
        folder, n = RUNS / f"{name}-{n}", n + 1
    if spec.get("folder"):
        spec["folder"] = str(Path(spec["folder"]).resolve())
    folder.mkdir(parents=True)
    write_json(folder / "studio.json", {"spec": spec, "state": "running", "created": time.time()})
    flags = {"creationflags": 0x08000000 | 0x00000200} if os.name == "nt" else {"start_new_session": True}
    with (folder / "train.log").open("wb") as log:
        subprocess.Popen(
            [sys.executable, "-X", "utf8", str(HERE), "--train", str(folder)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE.parent), **flags,
        )  # fmt: skip
    choose(folder.name)


def snippet(spec, name):
    """The same run in plain pyjepa, ready to copy."""
    kind = spec["kind"]
    lines = [
        "import pyjepa",
        "import torch",
        "",
        f'run = pyjepa.JEPA("{kind}", encoder="{spec["encoder"]}", img_size={spec["img_size"]}, patch_size={spec["patch_size"]}'
        + (f", action_dim={WORLDS[spec['world']].na})" if kind == "lewm" else ")"),
    ]
    if kind == "lewm":
        lines += [
            f"env = pyjepa.sim.make({spec['world']!r}, size={spec['img_size']})",
            f"data = pyjepa.sim.collect(env, episodes={spec['samples'] // 4}, seed={spec['seed']})",
            "from pyjepa.training.lewm import LeWMConfig",
            f"objective = LeWMConfig(lr={spec['lr']}, num_preds=4, sigreg_num_proj=256)",
        ]
    elif not spec.get("folder"):
        lines += ["# Pass your own training tensor as data."]
    data = json.dumps(spec["folder"]) if spec.get("folder") else "data"
    lines += [
        "run.fit(",
        f"    {data},",
        *["    objective=objective,"] * (kind == "lewm"),
        f"    epochs={spec['epochs']}, batch_size={spec['batch_size']}, lr={spec['lr']},",
        f'    output_dir="runs/{name}",',
        "    callbacks=[pyjepa.CollapseMonitor(every=20)],",
        ")",
    ]
    return "\n".join(lines)


def judge(run):
    """Is the model learning, or has it collapsed? Returns (dot, headline, reason)."""
    m = run.metrics
    rel, cos, std = (m.last("health", n) for n in ("relative_std", "mean_cosine", "mean_std"))
    sig = m.last("train", "loss_sigreg", "sigreg")
    if m.last("health", "finite") == 0 or any(
        v is not None and not np.isfinite(v) for v in (m.last("train", "loss"), rel)
    ):
        return (
            "warn",
            "The numbers broke",
            "The loss or the embeddings contain NaN or infinity. Lower the learning rate and look for broken images in the data.",
        )
    if rel is None and sig is None:
        return (
            "",
            "No readings yet",
            "Add pyjepa.CollapseMonitor() to your callbacks. Runs started here include it.",
        )
    if run.total and m.step < 0.12 * run.total and run.state != "done":
        return (
            "live",
            "Too early to say",
            "The first steps always look poor. Wait until about a tenth of the run is done.",
        )
    if (
        m.last("health", "collapsed")
        or (rel is not None and rel < 0.01)
        or (cos is not None and cos > 0.999)
        or (run.kind in ("lewm", "lejepa") and std is not None and std < 0.1)
    ):
        return "warn", "Nearly identical embeddings", "Check input diversity, alignment and regularization."
    if m.last("health", "low_rank"):
        return "warn", "Low rank", "The batch uses under 10% of the available dimensions."
    if rel is None or cos is None:
        return "", "No readings yet", "Enable CollapseMonitor to check feature diversity."
    if rel < 0.03:
        return (
            "warn",
            "Low variety",
            f"The embeddings differ by only {rel:.1%} of their size. Watch this number. It should not keep falling.",
        )
    return (
        "ok",
        "Healthy",
        f"Embeddings of different images differ by {rel:.0%} of their size, with mean cosine similarity {cos:.2f}.",
    )


# ══════════════════════════════════════════════════════════════════════════════
# 7. Models. Everything here needs pyjepa and torch, imported on first use
# ══════════════════════════════════════════════════════════════════════════════


@st.cache_resource(max_entries=4, show_spinner="Opening the model")
def load_model(path, stamp):
    import pyjepa

    model = pyjepa.open(path)
    return model, model.get_config()


def open_model(path):
    """The model and its settings, or None after telling the user what is wrong."""
    if not have("pyjepa"):
        st.info("Install pyjepa to open models: `pip install pyjepa`", icon=":material/download:")
        return None
    path = Path(path)
    source = (Run(path).weights or path) if path.is_dir() else path
    try:
        return load_model(str(path), source.stat().st_mtime)
    except Problem as error:
        st.warning(str(error), icon=":material/error:")
    except Exception as error:
        st.warning(
            f"This model could not be opened. {type(error).__name__}: {error}", icon=":material/error:"
        )
    return None


@st.cache_data(max_entries=8, show_spinner=False)
def gallery(path, size, count=320, seed=4):
    """Images to look at, and the true robot state when the images come from a built-in world."""
    run = Run(Path(path)) if Path(path).is_dir() else None
    folder = run.spec.get("folder") if run else ""
    if folder and Path(folder).is_dir():
        from PIL import Image

        files = [
            p
            for p in Path(folder).rglob("*")
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp")
        ][:count]
        images = [
            np.asarray(Image.open(p).convert("RGB").resize((size, size))).transpose(2, 0, 1) for p in files
        ]
        if images:
            return np.stack(images), None, None
    key = (run.spec.get("world") if run else "") or "rooms"
    world = WORLDS[key]
    s = world.sample(np.random.default_rng(seed), count)
    return world.render(s, size), s, key


def features(model, pixels, batch=128):
    """Mean patch embedding of every image."""
    import torch

    with torch.inference_mode():
        return torch.cat([model.encoder(x).mean(1) for x in tensor(pixels).split(batch)])


@st.cache_resource(show_spinner="Learning the physics of this world")
def built_in(world):
    return Dynamics(WORLDS[world])


@st.cache_resource(max_entries=3, show_spinner="Connecting the model to this world")
def trained(world, path, stamp):
    model, config = load_model(path, stamp)
    return Latent(WORLDS[world], model, config["img_size"])


def dream(model, states, actions, length):
    """What the model expects when it sees the real world only every `length` steps."""
    if not hasattr(model, "observe"):
        return imagine(model, states, actions, length)
    out = [states[:1]]
    for t in range(len(actions)):
        model.observe(states[t : t + 1], actions[t - 1] if t else None)
        if t % length == 0:
            out.append(model.rollout(None, actions[None, t : t + length])[0])
    return np.concatenate(out)


BUILT_IN = "Built-in model"


def brains(world, key):
    """Choose what predicts the future: the built-in model or a world model you trained."""
    mine = {
        r.name: r
        for r in runs()
        if r.kind == "lewm" and r.weights and r.spec.get("world", "rooms") == world and have("pyjepa")
    }
    options = [BUILT_IN, *mine]
    now = st.session_state.get("_brain")
    name = st.selectbox(
        "Model", options, index=options.index(now) if now in options else 0, key=f"brain_{key}_{world}"
    )
    st.session_state["_brain"] = name
    if name == BUILT_IN:
        return built_in(world), name
    run = mine[name]
    if open_model(run.path) is None:
        return built_in(world), BUILT_IN
    return trained(world, str(run.path), run.weights.stat().st_mtime), name


# ══════════════════════════════════════════════════════════════════════════════
# 8. Pages
# ══════════════════════════════════════════════════════════════════════════════

PRESETS = {
    "World model": (
        "Learns how a robot moves from images and actions. You can plan with it in the Planner.",
        dict(kind="lewm", world="rooms", samples=2000, epochs=18, img_size=32, patch_size=8),
    ),
    "Image model": (
        "Learns image features without labels, from a small built-in robot dataset.",
        dict(kind="lejepa", world="rooms", samples=2000, epochs=10, img_size=32, patch_size=8),
    ),
    "My images": (
        "Learns from a folder of your own images on this computer.",
        dict(kind="ijepa", world="", samples=0, epochs=20, img_size=64, patch_size=8),
    ),
}


@st.dialog("New run", width="medium")
def new_run():
    if not have("pyjepa"):
        st.info("Training needs pyjepa: `pip install pyjepa`", icon=":material/download:")
        return
    choice = (
        st.segmented_control(
            "What do you want to train?", list(PRESETS), default="World model", key="new_kind"
        )
        or "World model"
    )
    note, base = PRESETS[choice]
    st.caption(note)
    spec = {"encoder": "vit_micro", "batch_size": 64, "lr": 1e-3, "seed": 0, "folder": "", **base}
    if choice == "My images":
        spec["folder"] = (
            st.text_input("Folder with images", placeholder=r"C:\data\images", key="new_folder")
            .strip()
            .strip('"')
        )
    else:
        spec["world"] = (
            st.segmented_control(
                "Robot", list(WORLDS), format_func=lambda w: WORLDS[w].title, default="rooms", key="new_world"
            )
            or "rooms"
        )
    a, b = st.columns(2)
    name = a.text_input(
        "Name", value=f"{spec['kind']}-{spec['world'] or 'images'}", key=f"new_name_{choice}_{spec['world']}"
    )
    spec["epochs"] = b.number_input("Epochs", 1, 1000, spec["epochs"], key=f"new_epochs_{choice}")
    with st.expander("More settings"):
        a, b = st.columns(2)
        spec["encoder"] = a.selectbox(
            "Encoder", ["vit_micro", "vit_tiny", "vit_small", "vit_base"], key="new_encoder"
        )
        spec["lr"] = b.select_slider("Learning rate", [1e-4, 3e-4, 5e-4, 1e-3, 2e-3], 1e-3, key="new_lr")
        spec["batch_size"] = a.select_slider("Batch size", [8, 16, 32, 64, 128, 256], 64, key="new_batch")
        spec["img_size"] = b.select_slider(
            "Image size", [32, 64, 96, 128, 224], spec["img_size"], key=f"new_size_{choice}"
        )
        if choice != "My images":
            spec["samples"] = a.select_slider(
                "Samples", [500, 1000, 2000, 4000, 8000], 2000, key="new_samples"
            )
        spec["patch_size"] = 16 if spec["img_size"] >= 128 else 8
    with st.expander("The same run in Python"):
        st.code(snippet(spec, name), language="python")
    ready = choice != "My images" or Path(spec["folder"] or "?").is_dir()
    if not ready and spec["folder"]:
        st.caption("This folder was not found on the computer that runs the studio.")
    if st.button("Start training", type="primary", width="stretch", disabled=not ready, key="new_start"):
        start_run(name, spec)
        go("training")


def invite(head, text, key):
    """An honest empty state. Nothing in the studio is ever made-up data."""
    with card(f"empty_{key}"):
        empty(head, text)
        with st.container(horizontal=True, horizontal_alignment="center"):
            if st.button("Start a run", type="primary", icon=":material/add:", key=f"invite_{key}"):
                new_run()
            if st.button("Open the simulator", icon=":material/view_in_ar:", key=f"invite_sim_{key}"):
                go("simulator")


@st.cache_data(show_spinner=False)
def hero():
    world, rng = WORLDS["arm"], np.random.default_rng(12)
    s, g = world.task(rng)
    states, _ = control(world, world, s, g, steps=60)
    return states, world.points(g)[0], world.distance(states, np.repeat(g, len(states), 0))


def progress(run):
    m = run.metrics
    part = min(1.0, m.step / run.total) if run.total else 0
    spent = (time.time() if run.state == "running" else run.info.get("ended", run.changed)) - run.created
    left = spent / part * (1 - part) if part > 0.02 and run.state == "running" else None
    return part, spent, left


def blue_run(run, key):
    """The solid blue panel: one run at a glance."""
    m = run.metrics
    part, spent, left = progress(run)
    with card(f"blue_{key}"):
        st.html(
            f'<div class="on-blue"><div class="l" style="display:flex;gap:.45rem;align-items:center;font-size:.8rem">{dot(STATES.get(run.state, ("",))[0])}{esc(STATES.get(run.state, ("", run.state))[1])}'
            f'<span style="margin-left:auto">{esc(KINDS.get(run.kind, run.kind))}</span></div>'
            f'<div style="font-size:1.35rem;font-weight:600;letter-spacing:-.02em;margin:.5rem 0 1rem;overflow-wrap:anywhere">{esc(run.name)}</div></div>'
            + row(
                stat("Done", f"{part * 100:.0f}", "%"),
                stat("Time left" if left else "Time spent", clock(left or spent) if spent >= 1 else "–"),
                blue=True,
            )
            + f'<div class="on-blue"><div class="bar"><i style="width:{part * 100:.1f}%"></i></div></div>'
            + row(
                stat("Loss", num(m.last("train", "loss"))),
                stat("Step", num(m.step), f"/ {num(run.total)}" if run.total else ""),
                blue=True,
            )
        )


def overview():
    found = runs()
    a, b = st.columns([4, 1], vertical_alignment="bottom")
    with a:
        title("Overview", "Train a world model, check that it learns, then let it plan for a robot.")
    if b.button("New run", type="primary", icon=":material/add:", width="stretch", key="over_new"):
        new_run()
    left, right = st.columns([2.15, 1], gap="small")
    with left, st.container(key="card_flush_hero"):
        states, goal, far = hero()
        scene("hero", world="arm", real=states[:, :3], goal=goal, bars=far, rate=12, height=482, autoplay=True, spin=True,
              keys=[["Planned path", False]], hud=[{"label": "Distance to goal", "unit": "cm", "values": far * 100, "digits": 1}])  # fmt: skip
    active = next((r for r in found if r.state == "running"), found[0] if found else None)
    with right:

        @st.fragment(run_every=2 if active and active.state == "running" else None)
        def now():
            run = Run(active.path)
            blue_run(run, "now")
            if run.state != active.state:
                st.rerun()

        if active:
            now()
        else:
            with card("blue_start"):
                st.html(
                    '<div class="on-blue"><div style="font-size:1.35rem;font-weight:600;letter-spacing:-.02em">Your first world model</div><p style="margin:.4rem 0 .2rem;font-size:.88rem;line-height:1.45">It learns two rooms and a doorway from images. Then it plans a way through. About 4 minutes on a laptop.</p></div>'
                )
                if st.button("Create it now", width="stretch", key="over_first"):
                    new_run()
        with card("tools", "Go to"):
            for page, icon, text in (
                ("simulator", ":material/view_in_ar:", "Watch a model imagine"),
                ("planner", ":material/route:", "Let a model plan"),
                ("models", ":material/upload:", "Upload a model"),
            ):
                if st.button(text, icon=icon, width="stretch", key=f"go_{page}"):
                    go(page)
    healthy = [r for r in found if judge(r)[0] == "ok"]
    with card("kpis"):
        device, note = compute()
        size = sum(r.weights.stat().st_size for r in found if r.weights) / 1e6
        st.html(row(
            stat("Runs", len(found), note=f"{sum(r.state == 'running' for r in found)} training now"),
            stat("Healthy", len(healthy), f"/ {len(found)}", "not collapsed", mark="ok" if healthy else ""),
            stat("Saved models", num(size), "MB", "best checkpoints"),
            stat("Computer", device, note=note),
        ))  # fmt: skip
    a, b = st.columns([1.5, 1], gap="small")
    with a, card("recent", "Recent runs", str(RUNS)):
        if found:
            st.html(table(["Name", "Model", "State", "Health", "Loss", "Started"], [
                [r.name, KINDS.get(r.kind, r.kind), ("html", r.badge), ("html", f'<span class="chip">{dot(judge(r)[0])}{esc(judge(r)[1])}</span>'), num(r.metrics.last("train", "loss")), ago(r.created)]
                for r in found[:6]
            ]))  # fmt: skip
        else:
            empty(
                "No runs yet",
                "Runs appear here as soon as training starts, also those started from your own Python code.",
            )
    with b, card("path", "From images to a plan"):
        world = [r for r in healthy if r.kind == "lewm"]
        flags = [
            bool(found),
            bool(healthy),
            bool(st.session_state.get("_seen")),
            bool(st.session_state.get("_planned")),
        ]
        steps = [
            ("Train", "Start a run"),
            ("Check", "No collapse"),
            ("Look inside", "See what it sees"),
            ("Plan", "Reach a goal"),
        ]
        st.html(
            '<div class="steps">'
            + "".join(f'<div class="{"done" * f}"><b>{t}</b>{n}</div>' for f, (t, n) in zip(flags, steps))
            + "</div>"
        )
        st.caption(
            f"{world[0].name} is ready for the Planner."
            if world
            else "Train a world model to use your own model in the Planner."
        )


@st.cache_data(ttl=600, show_spinner=False)
def compute():
    if have("torch"):
        import torch

        if torch.cuda.is_available():
            return "GPU", torch.cuda.get_device_name(0)
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "GPU", "Apple silicon"
    return "CPU", f"{os.cpu_count()} threads"


def training():
    found = runs()
    a, b, c = st.columns([3, 1.4, 0.8], vertical_alignment="bottom")
    with a:
        title("Training", "Live numbers from every run. Closing this page does not stop training.")
    if c.button("New run", type="primary", icon=":material/add:", width="stretch", key="train_new"):
        new_run()
    if not found:
        return invite(
            "Nothing is training",
            "Start a run here, or point the studio at a folder of pyjepa runs.",
            "train",
        )
    with b:
        chosen = pick(found, "train")

    @st.fragment(run_every=2 if chosen.state == "running" else None)
    def live():
        run = Run(chosen.path)
        m = run.metrics
        going = run.state == "running"
        left, right = st.columns([1, 2.15], gap="small")
        with left:
            blue_run(run, "train")
            if going:
                asked = (run.path / "STOP").exists()
                if st.button(
                    "Stopping after this epoch" if asked else "Stop after this epoch",
                    icon=":material/stop:",
                    width="stretch",
                    disabled=asked or not run.info,
                    key="train_stop",
                ):
                    (run.path / "STOP").touch()
                    st.rerun(scope="fragment")
            mark, head, _ = judge(run)
            with card("train_side"):
                facts = [
                    ("Health", head),
                    ("Learning rate", num(m.last("train", "lr"))),
                    ("Gradient size", num(m.last("train", "grad_norm"))),
                    (
                        "Best validation loss",
                        num(min((v for v in m.get("val", "loss")[1] if np.isfinite(v)), default=None)),
                    ),
                    (
                        "Epoch",
                        f"{m.epoch} / {(run.config.get('training') or {}).get('epochs') or run.spec.get('epochs', '–')}",
                    ),
                ]
                st.html(pairs([f for f in facts if f[1] != "–"]))
        with right, card("train_loss", "Loss", "drag to zoom, double-click to reset"):
            if m.get("train", "loss")[0]:
                chart(
                    "loss",
                    [
                        ("Training", *m.get("train", "loss")),
                        ("Validation", *m.get("val", "loss"), {"dash": True, "color": INK}),
                    ][: 1 + bool(m.get("val", "loss")[0])],
                    330,
                    live=going,
                )
            elif run.state == "failed":
                st.html(verdict("warn", "This run failed", run.info.get("error", "Read the log below.")))
            elif going:
                empty(
                    "Preparing",
                    "Building the dataset and the model. The first numbers arrive in a few seconds.",
                )
            else:
                empty("No numbers", "This run stopped before the first step. Read the log below.")
        parts = [
            (n.removeprefix("loss_"), *m.get("train", n))
            for n in ("loss_pred", "prediction", "loss_sigreg", "sigreg")
            if m.get("train", n)[0]
        ]
        if parts:
            words = {
                "pred": "Prediction error",
                "prediction": "Prediction error",
                "sigreg": "SIGReg, the guard against collapse",
            }
            for box, (name, x, y) in zip(st.columns(len(parts), gap="small"), parts):
                with box, card(f"part_{name}", words.get(name, name)):
                    chart(
                        f"part_{name}",
                        [(words.get(name, name).split(",")[0], x, y)],
                        190,
                        zero=True,
                        live=going,
                    )
        if run.state != chosen.state:
            st.rerun()

    live()
    a, b = st.columns(2, gap="small")
    with a, st.expander("Log"):
        log = chosen.path / "train.log"
        st.code(
            log.read_text("utf8", "replace")[-6000:]
            if log.exists()
            else "Runs started from Python print their log in your own terminal.",
            language=None,
            height=280,
        )
    with b, st.expander("The same run in Python"):
        if chosen.spec:
            st.code(snippet(chosen.spec, chosen.name), language="python")
        else:
            st.json(chosen.config or {"config": "not saved"})


def flat(d, lead=""):
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            yield from flat(v, f"{lead}{k}.")
        else:
            yield f"{lead}{k}", v


def compare():
    title("Compare", "Put runs on top of each other and see which setting made the difference.")
    found = [r for r in runs() if r.metrics.step]
    if len(found) < 2:
        return invite(
            "Compare needs two runs",
            "Change one setting at a time, for example the learning rate.",
            "compare",
        )
    by = {r.name: r for r in found}
    with st.container(key="bar_compare"):
        a, b = st.columns([3, 1])
        names = a.multiselect("Runs", list(by), default=list(by)[:3], max_selections=6, key="cmp_runs")
        options = list(
            dict.fromkeys(
                f"{s} / {n}"
                for r in names
                for s in ("train", "val", "health")
                for n in by[r].metrics.names(s)
                if not n.startswith(("std/", "grad/"))
            )
        )
        what = b.selectbox("Measure", options, key="cmp_what") if options else None
    if not what:
        return empty("Choose at least one run", "Then pick what to measure.")
    split, name = what.split(" / ")
    with card("cmp", what.replace("/", " "), "click a name to hide it"):
        chart(
            "cmp",
            [(r, *by[r].metrics.get(split, name)) for r in names if by[r].metrics.get(split, name)[0]],
            380,
        )
    settings = [dict(flat({k: v for k, v in by[r].config.items() if k != "env"})) for r in names]
    keys = sorted({k for s in settings for k in s if "output_dir" not in k})
    different = [k for k in keys if len({str(s.get(k, "–")) for s in settings}) > 1]
    with card("diff", "What is different", f"{len(keys) - len(different)} other settings are the same"):
        rows = [
            ["Last value", *[num(by[r].metrics.last(split, name)) for r in names]],
            [
                "Health",
                *[
                    ("html", f'<span class="chip">{dot(judge(by[r])[0])}{esc(judge(by[r])[1])}</span>')
                    for r in names
                ],
            ],
        ]
        st.html(table(["", *names], rows + [[k, *[s.get(k, "–") for s in settings]] for k in different]))


@st.cache_data(max_entries=8, show_spinner="Testing the predictions")
def baselines(path, stamp):
    """One-step error of a world model against two tricks that need no learning."""
    import torch

    model, config = load_model(path, stamp)
    world = WORLDS[Run(Path(path)).spec.get("world") or "rooms"]
    h = model.history_size
    s, a = clips(world, 256, h, 77)
    px = world.render(s.reshape(-1, world.ns), config["img_size"]).reshape(
        256, h + 1, 3, config["img_size"], config["img_size"]
    )
    with torch.inference_mode():
        z = model.encode({"pixels": tensor(px)})["emb"]
        act = torch.from_numpy(a).float()

        def error(actions):
            guess = model.rollout_latent(
                {"context_emb": z[:, :h], "past_actions": actions[:, : h - 1]}, actions[:, None, h - 1 :]
            )[:, 0, -1]
            return float((guess - z[:, h]).square().mean())

        return {
            "model": error(act),
            "wrong": error(act[torch.randperm(256, generator=torch.Generator().manual_seed(0))]),
            "copy": float((z[:, h - 1] - z[:, h]).square().mean()),
        }


def health():
    found = runs()
    a, b = st.columns([3, 1.4], vertical_alignment="bottom")
    with a:
        title(
            "Health",
            "A low loss can hide a model that learned nothing. This page tells you which one you have.",
        )
    if not found:
        return invite("Nothing to check yet", "Health readings appear while a run trains.", "health")
    with b:
        run = pick(found, "health")
    m = run.metrics
    left, right = st.columns([1.5, 1], gap="small")
    with left, card("verdict"):
        st.html(verdict(*judge(run)))
        st.html("<div style='height:.4rem'></div>" + row(
            stat("Variety", num((m.last("health", "relative_std") or 0) * 100) if m.last("health", "relative_std") is not None else "–", "%", "0 means every image looks the same"),
            stat("Similarity", num(m.last("health", "mean_cosine")), "", "1 means every image looks the same"),
            stat("Directions used", num(m.last("health", "effective_rank")), "", "effective rank, higher is richer"),
        ))  # fmt: skip
    with right, card("beats", "Does it beat simple tricks?", "one-step error, lower is better"):
        if run.kind == "lewm" and run.weights and have("pyjepa") and run.spec.get("world"):
            try:
                e = baselines(str(run.path), run.weights.stat().st_mtime)
                top = max(e.values()) or 1
                words = {
                    "model": "Your model",
                    "wrong": "Your model, wrong actions",
                    "copy": "Repeat the last frame",
                }
                st.html(
                    "".join(
                        f'<div style="display:flex;justify-content:space-between;font-size:.82rem;margin-top:.7rem"><span>{words[k]}</span><b style="font-weight:500">{num(v)}</b></div><div class="bar" style="margin:.25rem 0 0"><i style="width:{v / top * 100:.1f}%;{"" if k == "model" else "background:#A9B8EA"}"></i></div>'
                        for k, v in e.items()
                    )
                )
                good = e["model"] < 0.7 * min(e["wrong"], e["copy"])
                st.caption(
                    "It uses the actions and understands motion."
                    if good and judge(run)[0] == "ok"
                    else "It does not clearly beat the tricks, or it has collapsed. Do not plan with it yet."
                )
            except Exception as error:
                st.caption(f"This test did not run: {error}")
        else:
            st.caption("This test needs a finished world model trained on one of the built-in robots.")
    if not m.names("health"):
        return
    a, b = st.columns(2, gap="small")
    with a, card("h1", "Variety and similarity over time"):
        chart(
            "h1",
            [
                ("Variety", *m.get("health", "relative_std")),
                ("Similarity", *m.get("health", "mean_cosine"), {"color": INK}),
            ],
            230,
            plain=True,
        )
    with b, card("h2", "Directions used over time", "effective rank"):
        chart("h2", [("Effective rank", *m.get("health", "effective_rank"))], 230, plain=True, zero=True)
    a, b = st.columns(2, gap="small")
    with a, card("h3", "Feature spread", "standard deviation"):
        names = [n for n in ("std/min", "std/median", "std/max") if n in m.names("health")]
        if names:
            chart(
                "h3",
                [(name.split("/")[1].capitalize(), *m.get("health", name)) for name in names],
                230,
                zero=True,
            )
        else:
            st.caption("No spread summaries yet. Use CollapseMonitor during training.")
    with b, card("h4", "Gradient size by part"):
        grads = [
            (n[5:], *m.get("health", n))
            for n in m.names("health")
            if n.startswith("grad/") and any(v > 0 for v in m.get("health", n)[1])
        ]
        if grads:
            chart("h4", grads[:6], 230)
        st.caption("A line at zero means that part is not learning.")


def tint(tokens):
    """Three main directions of the patch features as blends of milk, blue and black."""
    x = tokens - tokens.mean(0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    p = u[:, :3] * s[:3]
    p = p / (np.abs(p).max(0) + 1e-9)
    p *= np.sign(p[np.abs(p).argmax(0), range(3)])
    e = np.exp(2.6 * p)
    return e / e.sum(1, keepdims=True) @ np.array([[28, 63, 180], [251, 250, 246], [0, 0, 0]])


@st.cache_data(max_entries=32, show_spinner="Looking inside")
def layers(path, stamp, pixels):
    import torch

    from pyjepa.explain import attention_map, prediction_error

    model, config = load_model(path, stamp)
    x = tensor(pixels)[None]
    with torch.inference_mode():
        t = model.encoder(x)[0]
        unit = torch.nn.functional.normalize(t, dim=-1)
        sim = (unit @ unit.T).numpy()
        att = attention_map(model.encoder, x)[0].mean(0).numpy()
    n = len(t)
    side = int(n**0.5)
    low = float(sim.min())
    floor = min(low, 0.9)
    warn = (
        " Everything is nearly identical, so this model does not tell the parts of the image apart."
        if low > 0.97
        else ""
    )
    out = [
        dict(
            name="Similarity",
            title="Parts the model finds alike",
            kind="pair",
            data=code64((sim - floor) / (1 - floor) * 255),
            note=f"Point at a patch. Darker means more similar. Similarity in this image goes from {low:.2f} to 1.{warn}",
        ),
        dict(
            name="Attention",
            title="Where this patch looks",
            kind="pair",
            data=code64(att / att.max(1, keepdims=True) * 255),
            note="Last layer, average of all heads. Attention shows how information moves. It does not prove what caused a result.",
        ),
        dict(
            name="Features",
            title="Main features as color",
            kind="rgb",
            data=code64(tint(t.numpy())),
            note="Patches with the same color carry the same kind of information. The colors are relative to this image.",
        ),
    ]
    if config["name"] == "ijepa":
        torch.manual_seed(0)
        with torch.inference_mode():
            total, count = np.zeros((side, side)), np.zeros((side, side))
            for _ in range(16):
                batch = model.prepare_batch(x)
                p, y = model(*batch)[:2]
                e = prediction_error(p, y, batch[2], (side, side))[0].numpy()
                total, count = total + np.nan_to_num(e), count + np.isfinite(e)
        e = total / np.maximum(count, 1)
        out.append(
            dict(
                name="Surprise",
                title="Hard to predict",
                kind="map",
                data=code64(e / (e.max() + 1e-12) * 255),
                note=f"Darker patches were harder to guess from the rest of the image. Average of 16 masks, highest error {num(float(e.max()))}.",
            )
        )
    return out, side


@st.cache_data(max_entries=8, show_spinner="Comparing images")
def bank(path, stamp, size):
    from pyjepa.explain import state_probe

    model, _ = load_model(path, stamp)
    images, s, world = gallery(path, size)
    z = features(model, images)
    r2 = None
    if s is not None:
        import torch

        y, cut = torch.from_numpy(WORLDS[world].points(s)[:, : 2 if world == "rooms" else 3]), 240
        c = z - z[:cut].mean(0)
        v = torch.linalg.svd(c[:cut], full_matrices=False)[2][:24].T  # 24 directions. More would fit noise.
        r2 = state_probe(c[:cut] @ v, y[:cut], c[cut:] @ v, y[cut:])["r2"]
    return z, r2


def inspect():
    found = [r for r in runs() if r.weights and r.kind in ("lewm", "lejepa", "ijepa")]
    a, b = st.columns([3, 1.4], vertical_alignment="bottom")
    with a:
        title("Inspect", "See an image the way the model sees it. Move the pointer over the picture.")
    if not found:
        return invite("No model to look into", "Train a model first. It takes a few minutes.", "inspect")
    with b:
        run = pick(found, "inspect")
    opened = open_model(run.path)
    if not opened:
        return
    model, config = opened
    size, stamp = config["img_size"], run.weights.stat().st_mtime
    images, _, world = gallery(str(run.path), size)
    st.session_state["_seen"] = True
    left, right = st.columns([2, 1], gap="small")
    with right, card("source", "Image"):
        from pyjepa.studio.media import image_input

        file = image_input("Use your own image", "insp_file", limit=20)
        index = st.slider("Or a sample", 0, len(images) - 1, 3, key="insp_index", disabled=file is not None)
        if file:
            from PIL import Image

            try:
                pixels = np.asarray(Image.open(file).convert("RGB").resize((size, size))).transpose(2, 0, 1)
            except Exception:
                st.warning("This image could not be read.")
                pixels = images[index]
        else:
            pixels = images[index]
        st.caption(
            f"The model works at {size} × {size} pixels"
            + (
                f". This one was trained on “{WORLDS[world].title}”, so other images are new to it."
                if world
                else "."
            )
        )
    with left, card("lens"):
        rows, side = layers(str(run.path), stamp, pixels)
        _lens(
            key="lens",
            data={
                "image": picture(pixels),
                "rows": side,
                "cols": side,
                "focus": side * side // 2 + side // 2,
                "layers": rows,
            },
        )
    from pyjepa.explain import nearest_neighbors

    z, r2 = bank(str(run.path), stamp, size)
    with right, card("probe"):
        if r2 is None:
            st.html(stat("Known positions", "–", note="Your images have no robot positions to test against."))
        else:
            st.html(
                stat(
                    "Knows where the robot is",
                    num(max(r2, 0) * 100),
                    "%",
                    "A straight-line readout from the features, tested on unseen images (R²).",
                )
            )
    with card("near", "Images it finds most alike", "cosine similarity"):
        score, idx = nearest_neighbors(features(model, pixels[None]) - z.mean(0), z - z.mean(0), k=11)
        keep = [(float(s), int(i)) for s, i in zip(score[0], idx[0]) if file or int(i) != index][:10]
        st.html(
            '<div class="thumbs">'
            + "".join(
                f'<figure><img alt="Sample {i}" src="{picture(images[i])}">{s:.2f}</figure>' for s, i in keep
            )
            + "</div>"
        )
        st.caption("The average image is removed first, so small differences count.")


@st.cache_data(max_entries=32, show_spinner=False)
def walk(world, seed, steps, push):
    w, rng = WORLDS[world], np.random.default_rng(seed)
    s, actions = [w.sample(rng, 1)], random_actions(rng, 1, steps, w.na)[0]
    for t, a in enumerate(actions):
        s.append(w.step(s[-1], a[None]))
        if push and t + 1 == steps // 2:
            s[-1] = w.push(s[-1])
    return np.concatenate(s), actions


@st.cache_data(max_entries=8, show_spinner="Running the environment")
def gym_run(name, seed, steps):
    from pyjepa.sim import make

    try:
        env = make("gym:" + name)
    except Exception as error:
        raise Problem(f"{name} did not start. {error}") from error
    try:
        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        rows, frames = {"observation": [np.ravel(obs)], "action": [], "reward": []}, [env.render()]
        for _ in range(steps):
            a = env.action_space.sample()
            obs, reward, end, cut, _ = env.step(a)
            rows["observation"].append(np.ravel(obs))
            rows["action"].append(np.ravel(a))
            rows["reward"].append(float(reward))
            frames.append(env.render())
            if end or cut:
                break
    except Exception as error:
        raise Problem(f"{name} could not be shown. {error}") from error
    finally:
        env.close()
    from PIL import Image

    small = []
    for f in frames:
        i = Image.fromarray(np.asarray(f, np.uint8))
        i.thumbnail((560, 560))
        small.append(np.asarray(i))
    fps = env.metadata.get("render_fps") or 30
    return {k: np.stack(v) for k, v in rows.items()}, [picture(f, kind="JPEG") for f in small], fps


def gym_scene():
    if not have("gymnasium"):
        with card("gym_none"):
            empty("Gymnasium is not installed", "It adds hundreds of robot and control environments.")
            st.code('pip install "gymnasium[classic-control]"', language="bash")
        return
    with st.container(key="bar_gym"):
        a, b, c = st.columns([2, 2, 1], vertical_alignment="bottom")
        name = a.selectbox(
            "Environment",
            ["CartPole-v1", "Pendulum-v1", "Acrobot-v1", "MountainCar-v0"],
            key="gym_name",
            accept_new_options=True,
            help="Type any installed environment id, for example Hopper-v5.",
        )
        steps = b.slider("Longest episode", 50, 400, 150, 50, key="gym_steps")
        if c.button("Play again", icon=":material/casino:", width="stretch", key="gym_new"):
            st.session_state["_gym"] = st.session_state.get("_gym", 0) + 1
    try:
        data, frames, fps = gym_run(name, st.session_state.get("_gym", 0), steps)
    except Problem as error:
        return st.warning(str(error), icon=":material/error:")
    left, right = st.columns([2, 1], gap="small")
    with left, st.container(key="card_flush_gym"):
        total = np.concatenate([[0], np.cumsum(data["reward"])])
        scene(
            "gym",
            world="gym",
            real=[[0]],
            frames=frames,
            dt=1 / fps,
            rate=min(fps, 30),
            height=520,
            autoplay=True,
            bars=np.abs(np.concatenate([[0], data["reward"]])),
            keys=[["Random actions", False]],
            hud=[{"label": "Total reward", "unit": "", "values": total, "digits": 1}],
        )
    with right, card("gym_data", "What the robot measured"):
        o = data["observation"]
        chart(
            "gym_obs",
            [(f"Value {i + 1}", list(range(len(o))), o[:, i]) for i in range(min(o.shape[1], 6))],
            250,
            plain=True,
        )
        st.html(
            pairs(
                [
                    ("Steps", len(data["reward"])),
                    ("Observation size", o.shape[1]),
                    ("Action size", data["action"].shape[1]),
                ]
            )
        )
        download("Data", name.replace("/", "-"), data, "gym")
    st.caption("Actions here are random. Use pyjepa.sim.collect in Python to record windows for training.")


def external_scene(newton):
    import torch

    from pyjepa.sim import make

    st.caption("Run trusted local files only. The simulation uses constant input for 120 steps.")
    with st.form("external"):
        path = st.text_input(
            "Local URDF path" if newton else "Function on MATLAB path",
            "examples/pendulum.urdf" if newton else "pendulum_step",
        )
        if not newton:
            initial = st.text_input("Initial state, comma separated", "0, 0")
        controls = st.text_input("Control values, comma separated", "1")
        if not st.form_submit_button("Run simulation"):
            return
    try:
        u = [float(v) for v in controls.split(",")]
        if newton:
            env = make("newton:" + path, size=256)
        else:
            env = make("matlab:" + path, initial=[float(v) for v in initial.split(",")], action_dim=len(u))
        try:

            def state(x):
                return x[0].cpu().numpy() if newton else x

            trace = [state(env.reset()[0])]
            if newton:
                u = torch.tensor([u], device=env.device)
            for _ in range(120):
                trace.append(state(env.step(u)[0]))
            if newton:
                st.image(
                    env.render()[0].permute(1, 2, 0).cpu().numpy(),
                    caption="Final link centers · XZ projection",
                    width=256,
                )
            trace = np.stack(trace)
            chart(
                "external_state",
                [(f"State {i + 1}", list(range(len(trace))), v) for i, v in enumerate(trace.T)],
                xlabel="Step",
            )
            download(
                "Data",
                "simulation",
                {"state": trace, "action": np.tile([float(v) for v in controls.split(",")], (120, 1))},
                "ext",
            )
        finally:
            env.close()
    except Exception as exc:
        st.error(f"Simulation failed. {exc}")


def sensor_scene(world, states, actions):
    from pyjepa.sim.sensors import observe

    a, b, c = st.columns(3)
    noise = a.slider("Noise standard deviation", 0.01, 0.3, 0.05)
    missing = b.slider("Missing frames (%)", 0, 100, 30)
    bad = c.slider("Bad frames (%)", 0, 100, 5)
    enabled = st.toggle("Filter measurements")
    result = observe(world, states[None], actions[None], noise=noise, missing=missing / 100, bad=bad / 100)
    z = result["measurement"][0, :, :2].numpy()
    estimate = result["estimate"][0, :, :2].numpy()
    time = st.slider("Frame", 1, len(states) - 1, len(states) - 1)
    paths = [(states[: time + 1, :2], "#242423")]
    if enabled:
        values, vectors = np.linalg.eigh(result["cov"][0, time, :2, :2].numpy())
        angle = np.linspace(0, 2 * np.pi, 96)
        ellipse = (np.stack((np.cos(angle), np.sin(angle)), 1) * np.sqrt(5.991 * values.clip(0))) @ vectors.T
        paths.extend([(estimate[: time + 1], "#1C3FB4"), (estimate[time] + ellipse, "#1C3FB4")])
    bound = max(
        1.0, np.abs(states[:, :2]).max() + 0.25, np.nanmax(abs(z)) + 0.1, *(np.abs(p).max() for p, _ in paths)
    )

    def project(p):
        return 180 + p * np.array([165, -165]) / bound

    svg = '<svg viewBox="0 0 360 360" width="100%" style="max-width:420px">'
    for x, y in project(z[: time + 1]):
        if np.isfinite([x, y]).all():
            svg += f'<circle cx="{x}" cy="{y}" r="2" fill="#CE6727"/>'
    for p, color in paths:
        coords = " ".join(f"{x},{y}" for x, y in project(p))
        svg += f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{coords}"/>'
    left, right = st.columns(2)
    with left:
        st.html(svg + "</svg>")
        st.caption(
            ("Position" if world.key == "rooms" else "First two joint angles")
            + " · Black truth · Orange measurements"
            + (" · Blue estimate and 95% ellipse" if enabled else "")
        )
    with right:
        if enabled:
            st.subheader("Surprise")
            y = result["surprise"][0].numpy()
            valid = np.flatnonzero(np.isfinite(y))
            chart(
                "innovations",
                [("Innovation", valid.tolist(), y[valid]), ("Gate", [0, len(y) - 1], [result["limit"]] * 2)],
                xlabel="Frame",
                zero=True,
            )
            st.caption(
                "Missing frames are skipped. Large innovations can indicate a bad frame or a real push."
            )


def simulator():
    title("Simulator", "Choose a scene to test a controller or inspect model predictions.")
    if "pending_scene" in st.session_state:
        st.session_state["sim_source"] = st.session_state.pop("pending_scene")
    source = st.selectbox(
        "Source",
        ["Built-in and Gymnasium", "MuJoCo arm", "MuJoCo gripper", "MuJoCo pen", "Newton URDF", "MATLAB function (experimental)"],
        key="sim_source",
    )
    if source == "MuJoCo pen":
        from pyjepa.robo.studio import pen_lab

        return pen_lab(chart, download)
    if source == "MuJoCo gripper":
        from pyjepa.robo.studio import grasp_lab

        return grasp_lab(chart, download)
    if source == "MuJoCo arm":
        from pyjepa.robo.studio import arm_lab

        return arm_lab(chart, download)
    if source.startswith(("Newton", "MATLAB")):
        return external_scene(source.startswith("Newton"))
    with st.container(key="bar_sim"):
        a, b, c, d = st.columns([2.2, 1.5, 1.7, 1], vertical_alignment="bottom")
        options = [*WORLDS, "gym"]
        world = (
            a.segmented_control(
                "Robot",
                options,
                format_func=lambda w: "Gymnasium" if w == "gym" else WORLDS[w].title,
                default="rooms",
                key="sim_world",
            )
            or "rooms"
        )
        if world != "gym":
            with b:
                model, name = brains(world, "sim")
            length = c.slider(
                "Steps between looks",
                1,
                40,
                15,
                key="sim_length",
                help="The model sees the real robot only this often. In between it must imagine.",
            )
            if d.button("New scene", icon=":material/casino:", width="stretch", key="sim_new"):
                st.session_state["_scene"] = st.session_state.get("_scene", 0) + 1
    if world == "gym":
        return gym_scene()
    w = WORLDS[world]
    left, right = st.columns([2, 1], gap="small")
    with right, card("sim_push"):
        push = st.toggle(
            "Push the robot halfway", key="sim_push", help="A shove the model cannot know about."
        )
    states, actions = walk(world, st.session_state.get("_scene", 0), 120, push)
    ghost = dream(model, states, actions, length)
    miss = np.linalg.norm(w.points(states) - w.points(ghost), axis=1)
    held = states[[max(0, (t - 1) // length * length) for t in range(len(states))]]
    still = np.linalg.norm(w.points(states) - w.points(held), axis=1)
    with left, st.container(key="card_flush_sim"):
        scene("sim", world=world, real=states[:, : w.shown], ghost=ghost[:, : w.shown], bars=miss, rate=12, height=584, autoplay=True, mark=60 if push else None,
              keys=[["Real", False], ["Imagined", True]], hud=[{"label": "Prediction error", "unit": "cm", "values": miss * 100, "digits": 1}])  # fmt: skip
    with right:
        with card("sim_stats"):
            st.html(row(
                stat("Mean error", num(miss[1:].mean() * 100), "cm", name),
                stat("If it assumed no motion", num(still[1:].mean() * 100), "cm", "repeat the last look"),
            ))  # fmt: skip
            better = 1 - miss[1:].mean() / max(still[1:].mean(), 1e-9)
            st.caption(
                f"The model removes {better:.0%} of the error."
                if better > 0
                else "The model is worse than assuming no motion. Look more often, or train longer."
            )
        with card("sim_chart", "Error over time"):
            x = (np.arange(len(miss)) * w.dt).round(2).tolist()
            chart(
                "sim_err",
                [("Model", x, miss * 100), ("No motion", x, still * 100, {"color": "#A39E90"})],
                190,
                plain=True,
                zero=True,
                unit="cm",
                xlabel="Second",
                marks=[{"x": 6, "label": "Push"}] if push else [],
            )
            download(
                "Data",
                f"{world}-simulation",
                {
                    "states": states,
                    "imagined": ghost,
                    "actions": actions,
                    "error": miss,
                    "dt": np.array([w.dt]),
                },
                "sim",
            )
    with st.expander("Sensor"):
        if st.toggle("Simulate sensor readings"):
            sensor_scene(w, states, actions)
    if hasattr(model, "r2"):
        st.caption(
            f"{name} predicts image embeddings. A small readout turns them into robot positions, and explains {model.r2:.0%} of the movement on unseen images (R²)."
        )
    else:
        st.caption(
            f"The built-in model learned this robot from {model.samples:,} example steps. It never sees the true physics."
        )


@st.cache_data(max_entries=32, show_spinner="Planning")
def plan_scene(world, name, stamp, seed, horizon, samples, rounds, mode):
    w = WORLDS[world]
    model = built_in(world) if name == BUILT_IN else trained(world, name, stamp)
    s, g = w.task(np.random.default_rng(seed + 5))
    options = dict(horizon=horizon, samples=samples, iters=rounds)
    began = time.perf_counter()
    if mode == "Think":
        if hasattr(model, "observe"):
            model.observe(s)
        _, history = cem(w, model, s, g, keep=70, **options)
        out = []
        for path, cost, best, mean in history:
            order = cost.argsort()
            path = np.concatenate([np.repeat(w.points(s)[None], len(path), 0), path], 1)[order]
            c = cost[order]
            out.append({"p": path, "c": (c - c[0]) / max(c[-1] - c[0], 1e-9), "best": best, "mean": mean})
        return s, w.points(g)[0], out, time.perf_counter() - began
    states, actions = control(
        w, model, s, g, steps=90, replan=4 if hasattr(model, "observe") else 2, **options
    )
    return (
        states,
        w.points(g)[0],
        (w.distance(states, np.repeat(g, len(states), 0)), actions),
        time.perf_counter() - began,
    )


def planner():
    st.session_state["_planned"] = True
    title("Planner", "The model imagines many futures, keeps the best ones, and tries again.")
    with st.container(key="bar_plan"):
        a, b, c, d, e = st.columns([1.5, 1.5, 1.3, 0.9, 1], vertical_alignment="bottom")
        world = (
            a.segmented_control(
                "Robot", list(WORLDS), format_func=lambda w: WORLDS[w].title, default="arm", key="plan_world"
            )
            or "arm"
        )
        with b:
            model, name = brains(world, "plan")
        mode = c.segmented_control("Show", ["Think", "Act"], default="Think", key="plan_mode") or "Think"
        with d.popover("Tune", width="stretch"):
            horizon = st.slider("Steps to look ahead", 6, 30, 16, key="plan_h")
            samples = st.select_slider(
                "Futures per round",
                [48, 96, 160, 320, 640],
                96 if hasattr(model, "observe") else 160,
                key=f"plan_n_{hasattr(model, 'observe')}",
            )
            rounds = st.slider("Rounds", 1, 6, 3, key="plan_r")
        if e.button("New goal", icon=":material/casino:", width="stretch", key="plan_new"):
            st.session_state["_goal"] = st.session_state.get("_goal", 0) + 1
    w = WORLDS[world]
    run = next((r for r in runs() if r.name == name), None) if name != BUILT_IN else None
    ref, stamp = (str(run.path), run.weights.stat().st_mtime) if run else (BUILT_IN, 0)
    first, goal, result, spent = plan_scene(
        world, ref, stamp, st.session_state.get("_goal", 0), horizon, samples, rounds, mode
    )
    left, right = st.columns([2, 1], gap="small")
    with left, st.container(key="card_flush_plan"):
        if mode == "Think":
            scene("plan", world=world, real=first[:, : w.shown], goal=goal, rounds=[{"p": r["p"], "c": r["c"]} for r in result], H=horizon, rate=13, height=560, autoplay=True, surface="blue",
                  keys=[["Best futures", False]], hud=[{"label": "Best score", "unit": "lower is better", "values": [r["best"] for r in result]}])  # fmt: skip
        else:
            far, actions = result
            scene("plan", world=world, real=first[:, : w.shown], goal=goal, bars=far, rate=12, height=560, autoplay=True, surface="paper",
                  keys=[["Real path", False]], hud=[{"label": "Distance to goal", "unit": "cm", "values": far * 100, "digits": 1}])  # fmt: skip
    with right:
        with card("plan_stats"):
            if mode == "Think":
                st.html(
                    row(
                        stat("Futures imagined", num(samples * rounds), "", f"{rounds} rounds of {samples}"),
                        stat("Time to think", num(spent * 1000), "ms", name),
                    )
                )
                chart(
                    "plan_cost",
                    [
                        ("Best", list(range(1, rounds + 1)), [r["best"] for r in result]),
                        (
                            "Average",
                            list(range(1, rounds + 1)),
                            [r["mean"] for r in result],
                            {"color": "#A39E90"},
                        ),
                    ],
                    170,
                    plain=True,
                    zero=True,
                    xlabel="Round",
                )
            else:
                ok = far[-1] < w.reach
                st.html(
                    verdict(
                        "ok" if ok else "warn",
                        "Goal reached" if ok else "Goal missed",
                        f"{num(far[-1] * 100)} cm from the goal after {len(actions) * w.dt:.1f} seconds. Close enough is {num(w.reach * 100)} cm.",
                    )
                )
                st.html(
                    "<div style='height:.5rem'></div>"
                    + row(stat("Steps", len(actions)), stat("Computer time", f"{spent:.2f}", "s"))
                )
                download(
                    "Plan",
                    f"{world}-plan",
                    {"states": first, "actions": actions, "distance": far, "goal": goal},
                    "plan",
                )
        with card("plan_test", "How often does it work?", "same goals for both"):
            count = 10 if hasattr(model, "observe") else 20
            tag = f"{world}|{ref}|{stamp}|{horizon}|{samples}|{rounds}"
            if st.button(f"Test on {count} new goals", width="stretch", key="plan_test"):
                bar, wins = st.progress(0.0), {"cem": 0, "random": 0}
                for i in range(count):
                    s, g = w.task(np.random.default_rng(1000 + i))
                    for policy in wins:
                        z, _ = control(
                            w,
                            model,
                            s,
                            g,
                            steps=90,
                            seed=i,
                            policy=policy,
                            replan=4 if hasattr(model, "observe") else 2,
                            horizon=horizon,
                            samples=samples,
                            iters=rounds,
                        )
                        wins[policy] += bool(w.distance(z[-1:], g)[0] < w.reach)
                    bar.progress((i + 1) / count)
                bar.empty()
                st.session_state.setdefault("_tests", {})[tag] = {k: v / count * 100 for k, v in wins.items()}
            score = st.session_state.get("_tests", {}).get(tag)
            if score:
                st.html(
                    row(
                        stat("Planner", num(score["cem"]), "%", name),
                        stat("Random moves", num(score["random"]), "%", "for comparison"),
                    )
                )
            else:
                st.caption("The planner and random moves get the same starts, goals and time.")


@st.cache_data(max_entries=16, show_spinner="Timing")
def speed(path, stamp):
    import torch

    model, config = load_model(path, stamp)
    x = torch.rand(1, 3, config["img_size"], config["img_size"])
    with torch.inference_mode():
        for _ in range(5):
            model.encoder(x)
        times = []
        for _ in range(30):
            t = time.perf_counter()
            model.encoder(x)
            times.append(time.perf_counter() - t)
    return float(np.median(times) * 1000)


def keep_upload(file):
    """Store an upload once, named by its content."""
    if "uploads" not in st.session_state:
        st.session_state["uploads"] = tempfile.TemporaryDirectory(prefix="pyjepa-")
    folder = Path(st.session_state["uploads"].name)
    data = file.getbuffer()
    path = folder / (hashlib.sha256(data).hexdigest()[:16] + Path(file.name).suffix.lower())
    if not path.exists():
        path.write_bytes(data)
    return path


def models():
    title("Models", "Open a trained model, test it and take it with you.")
    found = [r for r in runs() if r.weights]
    left, right = st.columns([1, 1.7], gap="small")
    with left, card("open", "Open a model"):
        file = st.file_uploader(
            "Drop a model file",
            type=["pt", "pth", "safetensors", "zip"],
            key="model_file",
            max_upload_size=512,
            help="A checkpoint, exported weights, or a whole run folder as .zip. Settings are found automatically.",
        )
        run = None
        if file:
            path = keep_upload(file)
        elif found:
            st.caption("Or choose a run")
            run = pick(found, "models")
            path = run.path
        else:
            st.caption("There are no runs with a checkpoint yet.")
            path = None
    if path is None:
        with right:
            return invite("No model yet", "Upload one, or train one in a few minutes.", "models")
    with right:
        opened = open_model(path)
    if not opened:
        return
    model, config = opened
    source = run.weights if run else path
    stamp, kind, size = source.stat().st_mtime, config["name"], config.get("img_size")
    name = run.name if run else Path(file.name).stem
    count = sum(p.numel() for p in model.parameters())
    core = sum(p.numel() for p in model.encoder.parameters())
    simple = kind in ("lewm", "lejepa", "ijepa") and int(config.get("num_frames") or 1) == 1
    with right, card("facts", name, KINDS.get(kind, kind)):
        st.html(row(
            stat("Parameters", num(count), "", f"{num(core)} in the encoder"),
            stat("One image", num(speed(str(path), stamp)) if simple else "–", "ms", "encoder on this CPU"),
            stat("File", num(source.stat().st_size / 1e6), "MB", source.suffix[1:]),
        ))  # fmt: skip
        parts = [(k, sum(p.numel() for p in m.parameters())) for k, m in model.named_children()]
        st.html(
            "<div style='height:.6rem'></div>"
            + table(
                ["Part", "Parameters", "Share"],
                [
                    [
                        k,
                        num(v),
                        (
                            "html",
                            f'<div class="bar" style="margin:0;min-width:120px"><i style="width:{v / count * 100:.1f}%"></i></div>',
                        ),
                    ]
                    for k, v in parts
                    if v
                ],
            )
        )
    with left, card("settings", "Settings"):
        st.html(
            pairs(
                [
                    (k.replace("_", " ").capitalize(), v)
                    for k, v in config.items()
                    if v is not None and not isinstance(v, dict)
                ][:14]
            )
        )
    if not simple:
        st.caption(
            "Tests and exports in the studio support image and world models. Use pyjepa.export in Python for this one."
        )
        return
    with right:
        a, b = st.columns(2, gap="small")
        with a, card("doctor", "Quick check"):
            st.caption("Trains a copy for 5 steps on one small batch. Your model does not change.")
            if st.button("Run the check", icon=":material/stethoscope:", width="stretch", key="doctor_go"):
                st.session_state["_doctor"] = (str(path), examine(model, config, str(path)))
            seen = st.session_state.get("_doctor")
            if seen and seen[0] == str(path):
                r = seen[1]
                if isinstance(r, str):
                    st.html(verdict("warn", "The check found a problem", r))
                else:
                    st.html(
                        verdict(
                            "ok" if r["loss_decreased"] else "warn",
                            "It can learn" if r["loss_decreased"] else "The loss did not fall",
                            f"Loss {num(r['losses'][0])} to {num(r['losses'][-1])}. Training needs at least {r['estimated_training_bytes'] / 1e6:,.0f} MB of memory, before activations.",
                        )
                    )
        with b, card("export", "Take it with you", "encoder only"):
            options = [".safetensors", ".pt2 (torch.export)"] + [".onnx"] * have("onnx")
            what = st.selectbox("Format", options, key="export_what", label_visibility="collapsed")
            if st.button("Prepare the file", width="stretch", key="export_go"):
                try:
                    st.session_state["_export"] = (str(path), what, export(model, what, size))
                except Exception as error:
                    st.warning(f"The export did not work. {type(error).__name__}: {str(error)[:300]}")
            ready = st.session_state.get("_export")
            if ready and ready[:2] == (str(path), what):
                st.download_button(
                    f"Save {num(len(ready[2]) / 1e6)} MB",
                    ready[2],
                    f"{name}-encoder{what.split()[0]}",
                    type="primary",
                    width="stretch",
                    key="export_save",
                    on_click="ignore",
                )
            if not have("onnx"):
                st.caption("For ONNX: `pip install onnx onnxscript`")


def examine(model, config, path):
    from types import SimpleNamespace

    import torch

    from pyjepa.doctor import doctor

    size, kind = config["img_size"], config["name"]
    torch.manual_seed(0)
    if kind == "lewm":
        n = config["action_dim"]
        world = next((w for w in WORLDS.values() if w.na == n), None)
        t = model.history_size + 1
        if world:
            s, a = collect(world, 16, t - 1, 5)
            px = tensor(world.render(s.reshape(-1, world.ns), size).reshape(16, t, 3, size, size))
            a = torch.from_numpy(np.concatenate([a, np.zeros((16, 1, n))], 1)).float()
        else:
            px, a = torch.rand(16, t, 3, size, size), torch.randn(16, t, n)
        batch = {"pixels": px, "action": a, "ep_idx": torch.arange(16)[:, None].expand(-1, t)}
    else:
        batch = tensor(gallery(path, size)[0][:16])
        if kind == "lejepa":
            batch = torch.stack([batch, (batch + 0.05 * torch.randn_like(batch)).clamp(0, 1)], 1)
    try:
        return doctor(SimpleNamespace(model=model), batch)
    except Exception as error:
        return f"{type(error).__name__}: {error}"


def export(model, what, size):
    import torch

    from pyjepa import export as ex

    x = torch.rand(1, 3, size, size)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder) / f"encoder{what.split()[0]}"
        if what == ".safetensors":
            ex.to_safetensors(model.encoder, path)
        elif what == ".onnx":
            ex.to_onnx(model.encoder, path, x)
        else:
            ex.to_pt2(model.encoder, path, x)
        return path.read_bytes()


TOOLS = [
    ("pyjepa", "pyjepa", "Models and training", "pip install pyjepa", ""),
    ("ROS recordings", "rosbags", "Open bags without a local ROS installation", 'pip install "pyjepa[robo]"', "Use Robotics → Recordings on Python 3.10+."),
    ("rosbridge", "websockets", "Live ROS camera and joint stream", 'pip install "pyjepa[robo]"', "Client library only. The robot runs rosbridge."),
    ("VLA evaluation", "vla_eval", "Connect to an external policy", 'pip install "pyjepa[vla]"', "Set PYJEPA_VLA_URL to your trusted server."),
    (
        "gymnasium",
        "gymnasium",
        "Hundreds of robot and control environments",
        'pip install "gymnasium[classic-control]"',
        "Works in the Simulator with random actions.",
    ),
    (
        "MuJoCo",
        "mujoco",
        "Accurate robot physics on the CPU",
        'pip install "pyjepa[robo]"',
        "Try the arm and gripper in Simulator, or install gymnasium[mujoco] for Gym tasks.",
    ),
    (
        "MATLAB files",
        "scipy",
        "Exchange .mat files",
        "pip install scipy",
        "Every simulation and plan can be saved as .mat.",
    ),
    (
        "MATLAB Engine",
        "matlab",
        "Run local MATLAB step functions",
        "pip install matlabengine",
        "Needs a matching MATLAB installation. Live functions are experimental.",
    ),
    (
        "NVIDIA Newton",
        "newton",
        "GPU physics built on Warp",
        'pip install "pyjepa[nvidia]"',
        "CPU or NVIDIA CUDA on Python 3.11+.",
    ),
    (
        "NVIDIA Isaac Lab",
        "isaaclab",
        "Large-scale robot training",
        "",
        "Needs its own installation. External integration.",
    ),
    (
        "ONNX",
        "onnx",
        "Run encoders outside PyTorch",
        "pip install onnx onnxscript",
        "Used by the export in Models.",
    ),
]


def connect():
    title("Connect", "Everything is optional. Install only what you need.")
    boxes = [box for _ in range(0, len(TOOLS), 4) for box in st.columns(4, gap="small")]
    for i, (box, (name, module, text, command, note)) in enumerate(zip(boxes, TOOLS)):
        ready = have(module)
        with box, card(f"tool_{i}"):
            v = version("matlabengine" if module == "matlab" else module) if ready else None
            st.html(
                f'<div style="display:flex;justify-content:space-between;align-items:center"><p class="t">{esc(name)}</p><span class="chip">{dot("ok" if ready else "")}{esc(v or ("Ready" if ready else "Not installed"))}</span></div><p style="font-size:.84rem;margin:.55rem 0 .2rem">{esc(text)}</p><p style="font-size:.78rem;color:var(--soft);margin:0">{esc(note)}</p>'
            )
            if command and not ready:
                st.code(command, language="bash", wrap_lines=True)
    left, right = st.columns([1, 1.7], gap="small")
    with left, card("mat", "Look into a data file", ".mat or .npz"):
        file = st.file_uploader(
            "Drop a file",
            type=["mat", "npz"],
            key="mat_file",
            max_upload_size=200,
            label_visibility="collapsed",
        )
        arrays = {}
        if file:
            try:
                if file.name.lower().endswith(".npz"):
                    import zipfile

                    with zipfile.ZipFile(file) as archive:
                        if sum(i.file_size for i in archive.infolist()) > 512 << 20:
                            raise ValueError("Unpacked file too large")
                    file.seek(0)
                    with np.load(file, allow_pickle=False) as z:
                        arrays = {k: z[k] for k in z.files}
                elif have("scipy"):
                    from pyjepa.io import load_mat as loadmat

                    arrays = {k: v for k, v in loadmat(file).items() if not k.startswith("__")}
                else:
                    st.warning("Install scipy to read .mat files.")
            except NotImplementedError:
                st.warning("This is a v7.3 file. In MATLAB, save it with: save('data.mat', '-v7')")
            except Exception as error:
                st.warning(f"This file could not be read. {type(error).__name__}")
            arrays = {
                k: v
                for k, v in arrays.items()
                if isinstance(v, np.ndarray) and v.dtype.kind in "biuf" and v.size > 1
            }
            if not arrays:
                st.caption("No number arrays were found.")
        name = st.selectbox("Array", list(arrays), key="mat_name") if arrays else None
        if name:
            st.html(
                pairs(
                    [
                        ("Size", " × ".join(map(str, arrays[name].shape))),
                        ("Type", arrays[name].dtype),
                        ("Smallest", num(float(np.nanmin(arrays[name])))),
                        ("Largest", num(float(np.nanmax(arrays[name])))),
                    ]
                )
            )
    with right, card("mat_view", name or "Preview"):
        if name:
            x = np.squeeze(arrays[name].astype(float))
            x = x.reshape(len(x), -1) if x.ndim > 1 else x[:, None]
            x = x.T if x.shape[0] < x.shape[1] and x.shape[0] <= 6 else x
            chart(
                "mat",
                [(f"Column {i + 1}", list(range(len(x))), x[:, i]) for i in range(min(x.shape[1], 6))],
                300,
                xlabel="Row",
            )
        else:
            empty(
                "Nothing open",
                "Save a simulation as .mat, open it here or in MATLAB, and check that both agree.",
            )


# ══════════════════════════════════════════════════════════════════════════════
# 9. App
# ══════════════════════════════════════════════════════════════════════════════


@st.dialog("Search", width="small")
def spotlight():
    found = runs()
    options = {f"Go to {p.title}": (k, None) for k, p in PAGES.items()}
    options |= {f"Watch {r.name}": ("training", r.name) for r in found}
    options |= {f"Check the health of {r.name}": ("health", r.name) for r in found}
    options |= {f"Look inside {r.name}": ("inspect", r.name) for r in found if r.weights}
    tasks = {
        "Lift a block · measure grip and slip": "MuJoCo gripper",
        "Reach a target · tune PID": "MuJoCo arm",
        "Spin a pen · compare thicknesses": "MuJoCo pen",
    }
    options.update({task: ("simulator", None) for task in tasks})
    choice = st.selectbox(
        "Search",
        list(options),
        index=None,
        placeholder="Find a task, page or run",
        key="spot",
        label_visibility="collapsed",
    )
    st.caption("Open this from anywhere with Ctrl K, or ⌘ K on a Mac.")
    if choice:
        page, name = options[choice]
        if choice in tasks:
            st.session_state["pending_scene"] = tasks[choice]
        if name:
            choose(name)
        go(page)


def inputs():
    from pyjepa.studio.media import inputs as show

    title("Inputs", "Capture a frame or a sound and inspect it before export.")
    show(chart, download)


def policy():
    from pyjepa.studio.labs import policy_lab
    title("VLA · Policy lab", "Learn actions from camera images and instructions.")
    policy_lab(chart,download)


def recordings():
    from pyjepa.studio.labs import recordings as show
    title("Robotics · Recordings", "Align camera frames, actions and joint positions.")
    show(chart,download)


def controls():
    from pyjepa.studio.labs import control_lab
    title("Robotics · Control design", "Simulate state-space models with SciPy, including numeric MATLAB exports.")
    control_lab(chart,download)


def main():
    global PAGES
    st.set_page_config("pyjepa studio", ":material/blur_on:", layout="wide", initial_sidebar_state="auto")
    if st.get_option("theme.primaryColor") != BLUE and "_theme" not in st.session_state:
        for key, value in THEME.items():
            st.config.set_option(key, value)
        st.session_state["_theme"] = True
        st.rerun()
    st.html(CSS)
    page = lambda f, icon, name=None, **o: st.Page(
        f, title=name or f.__name__.capitalize(), icon=f":material/{icon}:", url_path=f.__name__, **o
    )  # noqa: E731
    groups = {
        "Studio": [page(overview, "space_dashboard", default=True), page(inputs, "perm_media")],
        "JEPA · Train": [
            page(training, "show_chart"),
            page(compare, "stacked_line_chart"),
            page(health, "ecg_heart"),
        ],
        "JEPA · Inspect": [page(inspect, "center_focus_strong"), page(models, "deployed_code")],
        "VLA · Vision-language-action": [page(policy, "smart_toy", "Policy lab")],
        "Robotics": [page(simulator, "view_in_ar"), page(planner, "route"),
                     page(recordings, "sensors"), page(controls, "tune", "Control design")],
        "System": [page(connect, "cable")],
    }
    PAGES = {p.title.lower(): p for g in groups.values() for p in g}
    current = st.navigation(groups)
    with st.sidebar:
        if st.button("Search", icon=":material/search:", width="stretch", shortcut="Mod+K", key="spot_open"):
            spotlight()
    current.run()


PAGES = {}
main()
