import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(r"D:/work/braintmp")
EXP = ROOT / "runs" / "adaptive-growth" / "2026-12-14-3a-snapshot-development"
OUT = ROOT / "neuron_growth_latest_2026-12-14.mp4"
POSTER = ROOT / "neuron_growth_latest_2026-12-14_poster.png"
FPS = 30
W, H = 1280, 720
SNAPSHOTS = [8, 16, 32, 64, 96, 128]
ARMS = ["K", "K-LR", "Z", "R", "T"]
ARM_COLORS = {
    "K": (148, 163, 184),
    "K-LR": (34, 211, 238),
    "Z": (251, 191, 36),
    "R": (249, 115, 22),
    "T": (167, 139, 250),
}
BG = (9, 14, 30)
PANEL = (17, 26, 48)
PANEL_2 = (20, 32, 58)
GRID = (53, 70, 104)
TEXT = (235, 241, 250)
MUTED = (155, 173, 204)
GREEN = (74, 222, 128)
RED = (248, 113, 113)


def font(size, bold=False):
    path = r"C:/Windows/Fonts/msyhbd.ttc" if bold else r"C:/Windows/Fonts/msyh.ttc"
    return ImageFont.truetype(path, size=size)


F = {s: font(s) for s in (16, 18, 20, 22, 24, 28, 32, 38, 46)}
FB = {s: font(s, True) for s in (16, 18, 20, 22, 24, 28, 32, 38, 46)}


def rgba(c, a=255):
    return tuple(c) + (a,)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def avg(xs, default=0.0):
    return mean(xs) if xs else default


def load_data():
    summary = json.loads((EXP / "summary.json").read_text(encoding="utf-8"))
    raw = {env: {t: {arm: [] for arm in ARMS} for t in SNAPSHOTS} for env in ("mixed", "structured")}
    for p in sorted(EXP.glob("seed-*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        for env in ("mixed", "structured"):
            for rec in data[env]["records"]:
                t = int(rec["t"])
                for arm in ARMS:
                    branch = rec["arms"][arm]
                    units = branch.get("units180") or []
                    route = [avg(u.get("routeRms", [])) for u in units]
                    raw[env][t][arm].append(
                        {
                            "units": len(units),
                            "route": avg(route),
                            "separation": avg([u.get("separation", 0.0) for u in units]),
                            "loss": float(branch.get("loss180") or 0.0),
                            "clean": float(branch.get("cleanAccuracy180") or branch.get("accuracy180") or 0.0),
                        }
                    )
    return summary, raw


def metrics_for(summary, raw, env, t):
    snap = next(x for x in summary[env]["bySnapshot"] if int(x["t"]) == t)
    out = {}
    for arm in ARMS:
        vals = raw[env][t][arm]
        out[arm] = {
            "gain": float(snap["arms"][arm].get("gain180", 0.0)),
            "useful": int(snap["arms"][arm].get("useful180", 0)),
            "units": avg([v["units"] for v in vals]),
            "route": avg([v["route"] for v in vals]),
            "separation": avg([v["separation"] for v in vals]),
            "loss": avg([v["loss"] for v in vals]),
            "clean": avg([v["clean"] for v in vals]),
        }
    return out


def rounded(draw, box, radius=18, fill=PANEL, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def text(draw, xy, s, size=20, fill=TEXT, bold=False, anchor=None):
    draw.text(xy, s, font=(FB if bold else F)[size], fill=fill, anchor=anchor)


def line_chart(draw, box, env_data, current_t):
    x0, y0, x1, y1 = box
    rounded(draw, box, radius=16, fill=PANEL_2)
    text(draw, (x0 + 18, y0 + 15), "效果：第180窗损失收益（相对 K）", 20, bold=True)
    plot = (x0 + 54, y0 + 56, x1 - 18, y1 - 34)
    px0, py0, px1, py1 = plot
    lo, hi = -0.015, 0.065
    for i in range(5):
        yy = py0 + i * (py1 - py0) / 4
        draw.line((px0, yy, px1, yy), fill=GRID, width=1)
        val = hi - i * (hi - lo) / 4
        text(draw, (px0 - 10, yy), f"{val:+.02f}", 16, MUTED, anchor="rm")
    for i, tval in enumerate(SNAPSHOTS):
        xx = px0 + i * (px1 - px0) / (len(SNAPSHOTS) - 1)
        draw.line((xx, py0, xx, py1), fill=(35, 49, 78), width=1)
        text(draw, (xx, py1 + 9), str(tval), 16, MUTED, anchor="ma")
    cur_i = SNAPSHOTS.index(current_t)
    cur_x = px0 + cur_i * (px1 - px0) / (len(SNAPSHOTS) - 1)
    draw.line((cur_x, py0, cur_x, py1), fill=(255, 255, 255, 120), width=2)
    for arm in ARMS:
        pts = []
        for tval in SNAPSHOTS:
            g = env_data[tval][arm]["gain"]
            xx = px0 + SNAPSHOTS.index(tval) * (px1 - px0) / (len(SNAPSHOTS) - 1)
            yy = py1 - (g - lo) / (hi - lo) * (py1 - py0)
            pts.append((xx, yy))
        color = ARM_COLORS[arm]
        draw.line(pts, fill=color, width=4, joint="curve")
        for xx, yy in pts:
            draw.ellipse((xx - 4, yy - 4, xx + 4, yy + 4), fill=color)
        xx, yy = pts[cur_i]
        draw.ellipse((xx - 8, yy - 8, xx + 8, yy + 8), outline=TEXT, width=2)
    lx = x0 + 18
    ly = y1 - 20
    for arm in ARMS:
        color = ARM_COLORS[arm]
        draw.line((lx, ly, lx + 20, ly), fill=color, width=4)
        text(draw, (lx + 27, ly), arm, 16, TEXT, anchor="lm")
        lx += 68 if arm != "K-LR" else 90


def accuracy_bars(draw, box, env_data, current_t):
    x0, y0, x1, y1 = box
    rounded(draw, box, radius=16, fill=PANEL_2)
    text(draw, (x0 + 18, y0 + 15), "效果：第180窗 clean accuracy", 20, bold=True)
    plot = (x0 + 52, y0 + 58, x1 - 20, y1 - 38)
    px0, py0, px1, py1 = plot
    lo, hi = 0.45, 0.95
    for i in range(6):
        yy = py1 - i * (py1 - py0) / 5
        draw.line((px0, yy, px1, yy), fill=GRID, width=1)
        val = lo + i * (hi - lo) / 5
        text(draw, (px0 - 10, yy), f"{val:.2f}", 16, MUTED, anchor="rm")
    barw = (px1 - px0) / len(ARMS) * 0.55
    gap = (px1 - px0) / len(ARMS)
    for i, arm in enumerate(ARMS):
        val = clamp(env_data[current_t][arm]["clean"], lo, hi)
        xx = px0 + gap * (i + 0.5)
        top = py1 - (val - lo) / (hi - lo) * (py1 - py0)
        draw.rounded_rectangle((xx - barw / 2, top, xx + barw / 2, py1), radius=8, fill=ARM_COLORS[arm])
        text(draw, (xx, top - 8), f"{val:.2f}", 16, TEXT, anchor="ms")
        text(draw, (xx, py1 + 12), arm, 18, ARM_COLORS[arm], bold=True, anchor="ma")


def draw_network(draw, box, arm, m, t, stage_phase):
    x0, y0, x1, y1 = box
    color = ARM_COLORS[arm]
    rounded(draw, box, radius=14, fill=(13, 21, 40), outline=(38, 54, 87), width=1)
    text(draw, (x0 + 16, y0 + 15), arm, 20, color, bold=True)
    text(draw, (x0 + 61, y0 + 16), f"n={m['units']:.1f}  sep={m['separation']:.2f}", 16, MUTED)
    cx = [x0 + 118, x0 + 224, x0 + 330]
    cy = (y0 + y1) / 2 + 5
    in_y = [cy - 22, cy + 22]
    hidden_n = 2 if m["units"] < 2.5 else 3
    hidden_y = [cy - 30, cy + 30] if hidden_n == 2 else [cy - 38, cy, cy + 38]
    strength = clamp(m["route"], 0.05, 1.2)
    edge_w = int(1 + 4 * strength / 1.2)
    for iy in in_y:
        for hy in hidden_y:
            draw.line((cx[0], iy, cx[1], hy), fill=rgba(color, 125), width=edge_w)
    for hy in hidden_y:
        draw.line((cx[1], hy, cx[2], cy), fill=rgba(color, 175), width=edge_w + 1)
    for iy in in_y:
        draw.ellipse((cx[0] - 9, iy - 9, cx[0] + 9, iy + 9), fill=(67, 85, 122), outline=TEXT, width=1)
    for j, hy in enumerate(hidden_y):
        is_new = hidden_n == 3 and j == 1
        pulse = 0.5 + 0.5 * math.sin(stage_phase * 2 * math.pi)
        if is_new:
            rr = 16 + int(5 * pulse)
            draw.ellipse((cx[1] - rr, hy - rr, cx[1] + rr, hy + rr), outline=rgba(color, 90), width=2)
        draw.ellipse((cx[1] - 12, hy - 12, cx[1] + 12, hy + 12), fill=color, outline=TEXT, width=1)
        if is_new:
            text(draw, (cx[1] + 20, hy), "+1", 16, color, bold=True, anchor="lm")
    draw.ellipse((cx[2] - 10, cy - 10, cx[2] + 10, cy + 10), fill=(226, 232, 240), outline=TEXT, width=1)
    # A moving activity dot makes the propagation visible without claiming raw spike timing.
    frac = (stage_phase * 1.4) % 1.0
    hy = hidden_y[0]
    dx = cx[0] + (cx[1] - cx[0]) * frac
    dy = in_y[0] + (hy - in_y[0]) * frac
    r = 4
    draw.ellipse((dx - r, dy - r, dx + r, dy + r), fill=TEXT)
    text(draw, (x1 - 15, y1 - 15), f"Δloss {m['gain']:+.03f}", 16, GREEN if m["gain"] >= 0 else RED, anchor="rs")


def draw_frame(env, t, stage_phase, summary, all_raw, title_override=None):
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    env_name = "混合环境" if env == "mixed" else "结构化环境"
    text(draw, (40, 28), "神经元生长过程与效果", 38, TEXT, bold=True)
    text(draw, (42, 78), title_override or f"3A snapshot development · {env_name} · 30 seeds · 固定终点 180 窗", 20, MUTED)
    text(draw, (W - 40, 42), f"当前快照  t = {t}", 28, ARM_COLORS["Z"], bold=True, anchor="ra")
    text(draw, (W - 40, 80), "每个快照分支从同一初始网络独立训练", 16, MUTED, anchor="ra")
    left = (40, 122, 620, 682)
    right_top = (646, 122, 1240, 385)
    right_bottom = (646, 402, 1240, 682)
    rounded(draw, left, radius=18, fill=PANEL)
    text(draw, (62, 140), "结构变化：隐藏单元与通路强度", 22, TEXT, bold=True)
    text(draw, (62, 171), "端点单元来自 units180；边宽映射平均 route RMS", 16, MUTED)
    env_data = {tt: metrics_for(summary, all_raw, env, tt) for tt in SNAPSHOTS}
    y = 205
    for arm in ARMS:
        draw_network(draw, (60, y, 600, y + 88), arm, env_data[t][arm], t, stage_phase)
        y += 94
    line_chart(draw, right_top, env_data, t)
    accuracy_bars(draw, right_bottom, env_data, t)
    z = env_data[t]["Z"]
    k = env_data[t]["K"]
    note = f"Z：{z['units']:.0f} 个端点单元，Δloss {z['gain']:+.03f}，有益运行 {z['useful']}/30；K：{k['units']:.0f} 个单元"
    rounded(draw, (60, 658, 1240, 704), radius=12, fill=(25, 39, 68))
    text(draw, (76, 681), note, 18, TEXT, anchor="lm")
    return im


def draw_intro(summary, raw):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    text(d, (56, 72), "神经元生长过程与效果", 46, TEXT, bold=True)
    text(d, (60, 142), "最新 3A snapshot development 实验", 28, ARM_COLORS["Z"], bold=True)
    text(d, (60, 196), "把每个快照的独立训练分支串成一条可读的发育轨迹", 24, MUTED)
    text(d, (60, 258), "左侧：端点单元如何扩展；右侧：损失收益与 clean accuracy 如何变化", 22, TEXT)
    text(d, (60, 304), "主比较采用 mixed 与 structured 两种环境，固定终点为 180 个训练窗", 20, MUTED)
    # stylized preview network
    rounded(d, (760, 132, 1160, 520), radius=26, fill=PANEL)
    text(d, (800, 166), "从 2 个单元到 3 个单元", 24, TEXT, bold=True)
    for yy in (266, 378):
        d.ellipse((820, yy - 13, 846, yy + 13), fill=(67, 85, 122), outline=TEXT, width=1)
        d.ellipse((1030, yy - 13, 1056, yy + 13), fill=ARM_COLORS["Z"], outline=TEXT, width=1)
    d.ellipse((1030, 320, 1056, 346), fill=ARM_COLORS["Z"], outline=TEXT, width=1)
    d.ellipse((1120, 320, 1146, 346), fill=(226, 232, 240), outline=TEXT, width=1)
    for iy in (266, 378):
        for hy in (253, 333, 413):
            d.line((846, iy, 1030, hy), fill=rgba(ARM_COLORS["Z"], 130), width=4)
    for hy in (253, 333, 413):
        d.line((1056, hy, 1120, 333), fill=rgba(ARM_COLORS["Z"], 180), width=5)
    text(d, (60, 610), "视频按快照 8 → 16 → 32 → 64 → 96 → 128 播放，随后切换到另一环境。", 20, TEXT)
    text(d, (60, 650), "数据源：2026-12-14 3A snapshot development · 30 seeds", 18, MUTED)
    return im


def draw_outro(summary, raw):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    text(d, (56, 60), "180 窗终点：生长带来可测的效果差异", 38, TEXT, bold=True)
    text(d, (60, 112), "主比较读数来自同一批 30 个种子；正值表示相对 K 的损失下降", 20, MUTED)
    x0, y0 = 70, 190
    col_w = 205
    headers = ["策略", "单元数", "mixed Δloss", "structured Δloss", "mixed accuracy", "structured accuracy"]
    widths = [120, 120, 170, 190, 180, 210]
    x = x0
    for h, w in zip(headers, widths):
        text(d, (x, y0), h, 18, MUTED, bold=True)
        x += w
    for r, arm in enumerate(ARMS):
        yy = y0 + 48 + r * 65
        d.line((x0, yy - 22, 1180, yy - 22), fill=GRID, width=1)
        text(d, (x0, yy), arm, 24, ARM_COLORS[arm], bold=True)
        x = x0 + widths[0]
        for env in ("mixed", "structured"):
            m = metrics_for(summary, raw, env, 128)[arm]
            if env == "mixed":
                text(d, (x, yy), f"{m['units']:.0f}", 22, TEXT)
                x += widths[1]
                text(d, (x, yy), f"{m['gain']:+.03f}", 22, GREEN if m['gain'] >= 0 else RED)
                x += widths[2]
            else:
                text(d, (x, yy), f"{m['gain']:+.03f}", 22, GREEN if m['gain'] >= 0 else RED)
                x += widths[3]
        mm = metrics_for(summary, raw, "mixed", 128)[arm]
        ss = metrics_for(summary, raw, "structured", 128)[arm]
        text(d, (x, yy), f"{mm['clean']:.2f}", 22, TEXT)
        x += widths[4]
        text(d, (x, yy), f"{ss['clean']:.2f}", 22, TEXT)
    text(d, (60, 620), "提示：units180 是每个独立快照分支在第180窗的端点单元数；视频将它们作为发育轨迹展示。", 18, MUTED)
    text(d, (60, 660), "完整统计仍以实验报告与 summary.json 为准。", 18, MUTED)
    return im


def main():
    if not EXP.exists():
        raise SystemExit(f"Experiment directory not found: {EXP}")
    summary, raw = load_data()
    tmp = Path(tempfile.mkdtemp(prefix="neuron-growth-", dir=str(ROOT)))
    try:
        idx = 0
        # 1. Intro
        intro = draw_intro(summary, raw)
        for _ in range(30):
            intro.save(tmp / f"frame_{idx:05d}.png")
            idx += 1
        # 2. Both environments, each shown as a six-snapshot development sequence.
        for env in ("mixed", "structured"):
            for si, t in enumerate(SNAPSHOTS):
                for f in range(20):
                    phase = f / 19.0
                    frame = draw_frame(env, t, phase, summary, raw)
                    frame.save(tmp / f"frame_{idx:05d}.png")
                    idx += 1
            if env == "mixed":
                for f in range(18):
                    im = Image.new("RGB", (W, H), BG)
                    d = ImageDraw.Draw(im)
                    text(d, (W // 2, 290), "切换环境：mixed  →  structured", 38, TEXT, bold=True, anchor="mm")
                    text(d, (W // 2, 355), "同一协议、同一快照序列，观察环境对生长收益的影响", 22, MUTED, anchor="mm")
                    im.save(tmp / f"frame_{idx:05d}.png")
                    idx += 1
        # 3. Outro
        outro = draw_outro(summary, raw)
        for _ in range(36):
            outro.save(tmp / f"frame_{idx:05d}.png")
            idx += 1
        # Keep a poster for quick inspection.
        outro.save(POSTER)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg, "-y", "-loglevel", "error", "-framerate", str(FPS),
            "-i", str(tmp / "frame_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "18", "-movflags", "+faststart", str(OUT),
        ]
        subprocess.run(cmd, check=True)
        print(json.dumps({"video": str(OUT), "poster": str(POSTER), "frames": idx, "fps": FPS}, ensure_ascii=False))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
