#!/usr/bin/env python3
"""train_rl.py - learn the local obstacle-avoidance controller with tabular Q-learning in sim.py.

  python train_rl.py                    3000 episodes (~1-3 min on a laptop or the Jetson)
  python train_rl.py --episodes 6000 --out models/q_table.npz

Task in every episode: drive from a random start to a random goal 1-2 m away in a 3 m x 2 m
arena with 1-3 random boxes in between. Observation = (left, centre, right free distance,
bearing to the goal, obstacle beside left/right) -> 1792 discrete states (rl_policy.py). 5 actions.
Reward:  +10 x metres of progress towards the goal   -0.02 per step (be quick)
         -0.2 per step with something closer than 0.2 m in the centre (keep a distance)
         -10 and episode over on a collision          +10 and episode over at the goal
Q-learning update:  Q[s,a] += alpha * (r + gamma * max_a' Q[s',a'] - Q[s,a])
Exploration: epsilon-greedy, epsilon goes from 0.3 down to 0.02.
The learning curve (success rate per 200 episodes) is printed and saved next to the table.
"""
import os
import sys
import math
import time
import argparse

import numpy as np

import config as C
import drive_model as DM
import rl_policy as RL
import sim
from navigator import Navigator, Obs
from planner import GridMap

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.1
MAX_STEPS = 300
W, H = 3.0, 2.0


def random_episode(rng):
    "Random start/goal + boxes near the straight line between them."
    while True:
        sx, sy = rng.uniform(0.3, W - 0.3), rng.uniform(0.3, H - 0.3)
        ang = rng.uniform(-math.pi, math.pi)
        dist = rng.uniform(1.0, 2.0)
        gx, gy = sx + dist * math.cos(ang), sy + dist * math.sin(ang)
        if 0.3 < gx < W - 0.3 and 0.3 < gy < H - 0.3:
            break
    rects = []
    for _ in range(int(rng.integers(1, 4))):
        for _ in range(30):
            t = rng.uniform(0.3, 0.8)
            cx = sx + (gx - sx) * t + rng.normal(0, 0.12)
            cy = sy + (gy - sy) * t + rng.normal(0, 0.12)
            half = rng.uniform(0.05, 0.12)
            if math.hypot(cx - sx, cy - sy) > 0.4 and math.hypot(cx - gx, cy - gy) > 0.35:
                rects.append((cx - half, cy - half, cx + half, cy + half))
                break
    heading = math.atan2(gy - sy, gx - sx) + rng.normal(0, 0.5)
    return sim.World(W, H, rects), (sx, sy, heading), (gx, gy)


def observe(nav, policy, bot, world, goal, t):
    "Same state computation as on the robot: QPolicy.state() with the side memory."
    obs = bot.sense(world)
    sectors = nav.camera_sectors(obs)
    pose = bot.odom.pose
    bearing = DM.wrap_angle(math.atan2(goal[1] - pose[1], goal[0] - pose[0]) - pose[2])
    s, (l, c, r) = policy.state(sectors, bearing, pose, t)
    return s, min(l, c, r)


def run(episodes, seed, alpha=0.1, gamma=0.95, eps0=0.3, eps1=0.02, q=None, verbose=True, learn=True):
    "learn=False: greedy test run (no exploration, no updates) -> honest success / collision rate."
    if not learn:
        eps0 = eps1 = 0.0
    rng = np.random.default_rng(seed)
    q = RL.new_table() if q is None else q
    helper = Navigator(GridMap(W, H))            # only used for camera_sectors()
    policy = RL.QPolicy(q=q)                     # shares the table; used for state() + side memory
    curve, window = [], []
    t0 = time.time()
    for ep in range(episodes):
        eps = eps0 + (eps1 - eps0) * ep / max(1, episodes - 1)
        world, start, goal = random_episode(rng)
        bot = sim.SimRobot(start, rng)
        policy.memory.reset()
        t = 0.0
        s, _ = observe(helper, policy, bot, world, goal, t)
        d_prev = math.hypot(goal[0] - bot.x, goal[1] - bot.y)
        outcome = "timeout"
        for _ in range(MAX_STEPS):
            a = int(rng.integers(RL.N_ACTIONS)) if rng.random() < eps else int(np.argmax(q[s]))
            lin, ang = RL.ACTIONS[a]
            before = bot.collisions
            bot.step(world, lin, ang, DT)
            t += DT
            s2, nearest = observe(helper, policy, bot, world, goal, t)
            d = math.hypot(goal[0] - bot.x, goal[1] - bot.y)
            r = 10.0 * (d_prev - d) - 0.02
            if nearest < 0.2:
                r -= 0.2
            done = False
            if bot.collisions > before:
                r, done, outcome = r - 10.0, True, "collision"
            elif d < 0.15:
                r, done, outcome = r + 10.0, True, "goal"
            if learn:
                target = r if done else r + gamma * float(np.max(q[s2]))
                q[s, a] += alpha * (target - q[s, a])
            s, d_prev = s2, d
            if done:
                break
        window.append(outcome)
        if len(window) == 200:
            rate = window.count("goal") / 2.0
            crash = window.count("collision") / 2.0
            curve.append((ep + 1, rate, crash))
            if verbose:
                print("episodes %5d  eps %.2f  goal %5.1f %%  collision %5.1f %%  (%.0f s)"
                      % (ep + 1, eps, rate, crash, time.time() - t0), flush=True)
            window = []
    return q, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=8000)
    ap.add_argument("--test", type=int, default=600, help="greedy test episodes after training")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "models", "q_table.npz"))
    a = ap.parse_args()
    q, curve = run(a.episodes, a.seed)
    _, test = run(a.test, a.seed + 99, q=q.copy(), verbose=False, learn=False)
    goal = float(np.mean([g for _, g, _ in test])) if test else float("nan")
    crash = float(np.mean([c for _, _, c in test])) if test else float("nan")
    print("greedy test (%d new episodes): goal %.1f %%, collision %.1f %%" % (a.test, goal, crash))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    info = "Q-learning, %d episodes, seed %d; greedy test on %d new episodes: goal %.1f %%, collision %.1f %%" % (
        a.episodes, a.seed, a.test, goal, crash)
    RL.save_table(a.out, q, info)
    with open(os.path.splitext(a.out)[0] + "_curve.csv", "w") as f:
        f.write("episodes,goal_pct,collision_pct\n")
        for row in curve:
            f.write("%d,%.1f,%.1f\n" % row)
    visited = int(np.sum(np.any(q != 0, axis=1)))
    print("saved %s  (%d of %d states visited)\n%s" % (a.out, visited, RL.N_STATES, info))


if __name__ == "__main__":
    sys.exit(main())
