#!/usr/bin/env python3
"""make_figures.py - regenerate the README figures in docs/media/ (runs on a laptop, not the Jetson).

  docs/media/architecture.png    block diagram: sensors -> perception -> navigation -> motors
  docs/media/sim_static.gif      simulated delivery with 2 unmapped boxes
  docs/media/sim_person.gif      simulated delivery with a person crossing the route
  docs/media/sim_results.png     success rates from docs/RESULTS.md (run evaluate.py first)
  docs/media/real_paths.png      estimated paths of the completed real missions (docs/real_runs/*.csv)
  docs/real_runs/SUMMARY.md      one line per real mission log
  docs/media/cad_preview.png     preview of the 3D-printed parts in hardware/cad/

Needs: numpy, matplotlib, pillow (pip install -r requirements-dev.txt).
Usage:  python scripts/make_figures.py
"""
import io
import math
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "rover"))
import sim                                    # noqa: E402
from planner import GridMap                   # noqa: E402
from navigator import Navigator               # noqa: E402

MEDIA = os.path.join(ROOT, "docs", "media")


def architecture(path):
    "Block diagram of the ROS 2 nodes, the topics between them and the hardware at each end."
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=130)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, title, lines, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=color, ec="#333", lw=1.2))
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top", fontsize=10.5, weight="bold")
        ax.text(x + w / 2, y + h - 0.62, "\n".join(lines), ha="center", va="top", fontsize=8.3, linespacing=1.35)

    def arrow(x0, y0, x1, y1, label, dy=0.12):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#333"))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha="center", va="bottom", fontsize=8, family="monospace")

    hw, sw, ai = "#e8e8e8", "#dbe9f7", "#dff0d8"
    box(0.1, 2.3, 1.6, 1.6, "USB webcam", ["Lenovo FHD", "640x480, 15 FPS"], hw)
    box(2.3, 2.3, 2.0, 1.6, "camera_node", ["captures frames", "(ME 5990 lab node)"], sw)
    box(4.9, 2.3, 2.3, 1.6, "perception_node", ["floor segmentation", "(9 strips -> metres)", "visual gyro, motion",
                                                "AprilTag detection"], ai)
    box(7.8, 2.3, 2.0, 1.6, "nav_node", ["odometry", "A* planner", "state machine", "tag docking"], ai)
    box(7.8, 0.15, 2.0, 1.5, "motor_node", ["L298N driver", "software PWM", "0.5 s watchdog"], sw)
    box(4.9, 0.15, 2.3, 1.5, "TT motors x2", ["differential drive", "rear swivel caster"], hw)
    box(2.3, 0.15, 2.0, 1.5, "live view", ["http://<jetson>:8080", "(bringup.py)"], sw)

    arrow(1.7, 3.1, 2.3, 3.1, "frames")
    arrow(4.3, 3.1, 4.9, 3.1, "/image_raw")
    arrow(7.2, 3.1, 7.8, 3.1, "/obstacles")
    ax.text(7.5, 2.98, "/tags", ha="center", va="top", fontsize=8, family="monospace")
    ax.annotate("", xy=(8.4, 1.65), xytext=(8.4, 2.3), arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#333"))
    ax.text(8.32, 1.97, "/cmd_vel", ha="right", va="center", fontsize=8, family="monospace")
    ax.annotate("", xy=(9.3, 2.3), xytext=(9.3, 1.65), arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#777"))
    ax.text(9.38, 1.97, "/wheels (applied power,\nused for odometry)", ha="left", va="center", fontsize=7.5,
            color="#555")
    arrow(7.8, 0.9, 7.2, 0.9, "GPIO PWM")
    arrow(4.9, 2.6, 4.3, 1.4, "overlay", dy=-0.2)
    ax.text(0.1, 4.45, "Sensors  ->  processing / AI  ->  decision  ->  actuation   (all on the Jetson Orin Nano, ROS 2 Jazzy)",
            fontsize=9.5, color="#333")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def record_episode(scn, max_time=60.0, dt=0.1, delay_steps=2):
    "Same loop as sim.run_episode, but keeps every frame (robot pose, people, state, planned path)."
    rng = np.random.default_rng(scn["seed"] + 1000)
    world = sim.build_world(scn)
    bot = sim.SimRobot(scn["start"], rng)
    gm = GridMap.from_dict(scn["course"])
    nav = Navigator(gm, params={"delivery_wait": 0.5})
    nav.set_mission([(scn["goal_name"], scn["goal"])])
    nav.start()
    frames, poses, t = [], [], 0.0
    while t < max_time and nav.state not in ("DONE", "FAILED"):
        obs = bot.sense(world)
        poses.append(bot.odom.pose)
        lin, ang = nav.step(poses[max(0, len(poses) - 1 - delay_steps)], obs, t)
        if nav.pose_fix is not None:
            bot.odom.x, bot.odom.y = nav.pose_fix
            nav.pose_fix = None
        bot.step(world, lin, ang, dt)
        world.step(dt, (bot.x, bot.y, bot.radius))
        frames.append({"t": t, "pose": bot.pose, "trace": list(bot.trace), "state": nav.state,
                       "path": [tuple(p) for p in (nav.path or [])],
                       "movers": [m["pos"] for m in world.movers]})
        t += dt
    for _ in range(10):                          # hold the last frame for a second
        frames.append(frames[-1])
    return frames


def episode_gif(scn, path, title, every=2):
    "Animated top-down view of one simulated delivery."
    frames = record_episode(scn)
    c = scn["course"]
    W, H = c["width_m"], c["height_m"]
    images = []
    for f in frames[::every]:
        fig, ax = plt.subplots(figsize=(6.4, 6.4 * H / W + 0.5), dpi=80)
        ax.set_xlim(-0.05, W + 0.05)
        ax.set_ylim(-0.05, H + 0.05)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.add_patch(Rectangle((0, 0), W, H, fill=False, ec="#c0392b", lw=2))
        for r in scn["rects"]:
            ax.add_patch(Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1], fc="#e67e22", ec="none"))
        for tg in scn["tags"]:
            (tx, ty), a = tg["xy"], tg["facing"]
            ax.plot([tx - 0.08 * math.sin(a), tx + 0.08 * math.sin(a)],
                    [ty + 0.08 * math.cos(a), ty - 0.08 * math.cos(a)], color="k", lw=5)
        for (mx, my) in f["movers"]:
            ax.add_patch(Circle((mx, my), 0.10, fc="#8e44ad", ec="none"))
        if f["path"]:
            p = [f["pose"][:2]] + f["path"]
            ax.plot([q[0] for q in p], [q[1] for q in p], "--", color="#2980b9", lw=1.2)
        tr = f["trace"]
        ax.plot([q[0] for q in tr], [q[1] for q in tr], color="#27ae60", lw=2)
        x, y, th = f["pose"]
        ax.add_patch(Circle((x, y), 0.12, fc="#f1c40f", ec="#333"))
        ax.plot([x, x + 0.16 * math.cos(th)], [y, y + 0.16 * math.sin(th)], color="#333", lw=2)
        ax.set_title("%s   t = %4.1f s   state: %s" % (title, f["t"], f["state"]), fontsize=9)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        images.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=64))
    images[0].save(path, save_all=True, append_images=images[1:], duration=100 * every, loop=0, optimize=True)
    return frames[-1]["state"]


def results_chart(md_path, path):
    "Grouped bars of delivery success from the table in docs/RESULTS.md."
    rows = []
    for line in open(md_path, encoding="utf-8"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) > 5 and re.match(r"[\d.]+ %", cells[3]):
            rows.append((cells[0], cells[1], float(cells[3][:-2]), float(cells[4][:-2])))
    scen = ["static", "person crossing"]
    methods = ["rule-based + tag docking", "rule-based, no tags", "Q-learning + tag docking"]
    colors = ["#2a6fb0", "#9bbbe0", "#e08a3c"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=130, sharey=True)
    for ax, col, name in zip(axes, (2, 3), ("Delivered within 0.30 m", "Delivered within 0.15 m")):
        for i, m in enumerate(methods):
            vals = [next((r[col] for r in rows if r[0] == s and r[1] == m), 0) for s in scen]
            xs = np.arange(len(scen)) + (i - 1) * 0.26
            bars = ax.bar(xs, vals, 0.24, label=m, color=colors[i])
            ax.bar_label(bars, fmt="%.0f", fontsize=8)
        ax.set_xticks(range(len(scen)))
        ax.set_xticklabels(scen)
        ax.set_title(name, fontsize=10)
        ax.set_ylim(0, 110)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% of 40 simulated runs")
    axes[0].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def load_run(path):
    "One nav_node log (docs/real_runs/nav_*.csv) -> list of rows with numbers converted."
    import csv
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({"t": float(r["t"]), "enabled": r["enabled"] == "1", "state": r["state"],
                             "x": float(r["x"]), "y": float(r["y"])})
            except (TypeError, ValueError, KeyError):
                pass                              # a row cut off when the robot was switched off
    return rows


def summarize_run(rows):
    "Times (s after G) at which each goal was reached, the final state, and stall/back-up count."
    t0 = next((r["t"] for r in rows if r["enabled"]), rows[0]["t"])
    arrivals = [r["t"] - t0 for i, r in enumerate(rows)
                if r["state"] == "ARRIVED" and (i == 0 or rows[i - 1]["state"] != "ARRIVED")]
    states = [r["state"] for i, r in enumerate(rows) if i == 0 or rows[i - 1]["state"] != r["state"]]
    return {"arrivals": arrivals, "final": rows[-1]["state"], "backups": states.count("BACKUP"),
            "avoids": states.count("AVOID"), "duration": rows[-1]["t"] - t0}


def real_runs(folder, md_path, png_path):
    "Table (Markdown) of every logged mission and a plot of the estimated paths of the completed ones."
    import glob
    files = sorted(glob.glob(os.path.join(folder, "nav_*.csv")))
    lines = ["| Log | A reached (s after start) | Home reached (s) | Back-ups (stuck) | Avoid events | Result |",
             "|---|---|---|---|---|---|"]
    done = []
    for f in files:
        rows = load_run(f)
        s = summarize_run(rows)
        a = "%.0f" % s["arrivals"][0] if s["arrivals"] else "no"
        h = "%.0f" % s["arrivals"][1] if len(s["arrivals"]) > 1 else "no"
        if len(s["arrivals"]) > 1:
            result = "round trip"
            done.append((os.path.basename(f), rows))
        elif s["arrivals"]:
            result = "delivered, return failed"
        elif s["final"] == "FAILED":
            result = "no path found (FAILED)"
        else:
            result = "stopped before A"
        lines.append("| `%s` | %s | %s | %d | %d | %s |" % (os.path.basename(f), a, h, s["backups"], s["avoids"], result))
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Real-robot missions\n\nGenerated by `scripts/make_figures.py` from the `nav_node` logs in this "
                "folder (mission: start -> goal A -> home on `rover/maps/course.json`).\n\n" + "\n".join(lines) + "\n")

    import json
    course = json.load(open(os.path.join(ROOT, "rover", "maps", "course.json")))
    W, H = course["width_m"], course["height_m"]
    fig, ax = plt.subplots(figsize=(8, 8 * H / W + 0.6), dpi=130)
    ax.add_patch(Rectangle((0, 0), W, H, fill=False, ec="#c0392b", lw=2))
    for name, g in course["goals"].items():
        ax.plot(*g["tag"], "ks", ms=9)
        ax.annotate("tag " + ("A" if name == "A" else name), g["tag"], textcoords="offset points",
                    xytext=(-40 if g["tag"][0] > W / 2 else 8, 8), fontsize=9)
    sx, sy, _ = course["start"]
    ax.plot(sx, sy, "o", color="#27ae60", ms=10)
    ax.annotate("start", (sx, sy), textcoords="offset points", xytext=(8, -14), fontsize=9)
    colors = ["#2a6fb0", "#e08a3c", "#8e44ad", "#16a085", "#7f8c8d"]
    for (name, rows), col in zip(done, colors):
        rr = [r for r in rows if r["enabled"]]
        ax.plot([r["x"] for r in rr], [r["y"] for r in rr], color=col, lw=1.5, label=name[4:17])
    ax.set_aspect("equal")
    ax.set_xlim(-0.15, W + 0.15)
    ax.set_ylim(-0.15, H + 0.15)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Completed real missions: the robot's own pose estimate (camera gyro + motor model)", fontsize=10)
    ax.legend(fontsize=8, loc="upper right", frameon=False, title="log (date_time)", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(png_path, facecolor="white")
    plt.close(fig)
    return len(files), len(done)


def stl_preview(paths, png_path):
    "Shaded preview of binary STL files (the 3D-printed parts) side by side."
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(5 * len(paths), 4.2), dpi=120)
    for i, p in enumerate(paths):
        data = open(p, "rb").read()
        n = int(np.frombuffer(data[80:84], np.uint32)[0])
        rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        tri = rec["v"]
        normal = rec["n"] / (np.linalg.norm(rec["n"], axis=1, keepdims=True) + 1e-9)
        shade = 0.45 + 0.55 * np.clip(normal @ np.array([0.4, -0.5, 0.75]), 0, 1)
        ax = fig.add_subplot(1, len(paths), i + 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(tri, facecolors=np.outer(shade, [0.95, 0.8, 0.2]), linewidths=0))
        lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
        c, r = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_axis_off()
        ax.set_title("%s  (%.0f x %.0f x %.0f mm)" % (os.path.basename(p), *(hi - lo)), fontsize=9)
    fig.tight_layout()
    fig.savefig(png_path, facecolor="white")
    plt.close(fig)


def main():
    os.makedirs(MEDIA, exist_ok=True)
    architecture(os.path.join(MEDIA, "architecture.png"))
    print("static:", episode_gif(sim.make_scenario(4, 2, False), os.path.join(MEDIA, "sim_static.gif"),
                                 "Simulation, 2 unmapped boxes"))
    print("person:", episode_gif(sim.make_scenario(4, 2, True), os.path.join(MEDIA, "sim_person.gif"),
                                 "Simulation, person crossing"))
    results_chart(os.path.join(ROOT, "docs", "RESULTS.md"), os.path.join(MEDIA, "sim_results.png"))
    print("real runs: %d logs, %d round trips" % real_runs(os.path.join(ROOT, "docs", "real_runs"),
                                                          os.path.join(ROOT, "docs", "real_runs", "SUMMARY.md"),
                                                          os.path.join(MEDIA, "real_paths.png")))
    cad = os.path.join(ROOT, "hardware", "cad")
    stl_preview([os.path.join(cad, "chassis.stl"), os.path.join(cad, "upper_structure.stl")],
                os.path.join(MEDIA, "cad_preview.png"))
    print("figures written to", MEDIA)


if __name__ == "__main__":
    main()
