"""Analyze shadow-mode comparison runs (data/seed_*.json) and draw the report's figures.

  .venv/bin/python analyze_shadow.py --data data --figs docs/figures/shadow

Every exchange in a seed file was answered by every judge on the identical request, so
agreement and score comparisons are paired. Flight outcomes depend on which judge was
primary for that seed. Prints markdown tables (pasted into the report) and writes
<data>/shadow_stats.json and PNG figures.
"""
import argparse, glob, json, math, os, statistics
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from tactics import MANEUVERS as _RUBRICS

MANEUVERS = list(_RUBRICS)
PALETTE = ["#257de0", "#f47230", "#00b894"]          # validated categorical slots 1-3 (light)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
PRICE_PER_INPUT_TOKEN = 42e-9


def style(ax, title=None, xlabel=None, ylabel=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)


def short(judge):
    return {"qwen3-coder-30b": "coder-30b", "qwen3-4b-instruct": "4b"}.get(judge, judge)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def pearson(x, y):
    if len(x) < 3:
        return float("nan")
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float("nan")


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n."""
    if not n:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def scene_kind(obs):
    b = obs["sectors_blocked"]
    if (obs["target"].get("unseen_for_s") or 0) >= 1.0:
        lost = "target unseen ≥1 s"
    else:
        lost = "target in view"
    path = "open (0 blocked)" if b == 0 else "partly blocked (1-4)" if b < 5 else "fully blocked (5)"
    return path, lost


def load(data_dir):
    seeds = []
    for p in sorted(glob.glob(os.path.join(data_dir, "seed_*.json")),
                    key=lambda s: int(s.rsplit("_", 1)[1].split(".")[0])):
        seeds.append(json.load(open(p)))
    return seeds


def ok(r):
    return r.get("status") == 200 and isinstance(r.get("response"), dict) and "answers" in r["response"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--figs", default="docs/figures/shadow")
    a = ap.parse_args()
    os.makedirs(a.figs, exist_ok=True)
    seeds = load(a.data)
    judges = seeds[0]["judges"]
    color = {j: PALETTE[i] for i, j in enumerate(judges)}
    others = [j for j in judges if j != "jev"]
    stats = {"judges": judges, "seeds": len(seeds)}

    # ---------- flight outcomes ----------
    print("## Flight outcomes\n")
    print("| seed | primary | furthest point (m) | past low beam | collisions | target in view | reflex in control | judgments |")
    print("|---|---|---|---|---|---|---|---|")
    flights = []
    for d in seeds:
        m = d["flight"]
        flights.append({"seed": d["seed"], "primary": d["primary"], **{k: m[k] for k in (
            "max_x_m", "crossed_barrier", "collisions", "target_visible_pct", "steps_reflex_pct")},
            "calls": m["jev"]["calls"]})
        print(f"| {d['seed']} | {d['primary']} | {m['max_x_m']:.1f} | {'yes' if m['crossed_barrier'] else 'no'} | "
              f"{m['collisions']} | {m['target_visible_pct']:.1f}% | {m['steps_reflex_pct']:.1f}% | {m['jev']['calls']} |")
    print("\n| primary | runs | furthest point, mean (min-max) | past low beam | whole course (≥75 m) | collisions, total | target in view, mean |")
    print("|---|---|---|---|---|---|---|")
    by_primary = {}
    for j in judges:
        fs = [f for f in flights if f["primary"] == j]
        if not fs:
            continue
        xs = [f["max_x_m"] for f in fs]
        row = {"runs": len(fs), "max_x_mean": statistics.fmean(xs), "max_x_min": min(xs), "max_x_max": max(xs),
               "crossed": sum(f["crossed_barrier"] for f in fs), "full": sum(x >= 75 for x in xs),
               "collisions": sum(f["collisions"] for f in fs),
               "visible_mean": statistics.fmean(f["target_visible_pct"] for f in fs)}
        by_primary[j] = row
        print(f"| {j} | {row['runs']} | {row['max_x_mean']:.1f} ({row['max_x_min']:.1f}-{row['max_x_max']:.1f}) | "
              f"{row['crossed']}/{row['runs']} | {row['full']}/{row['runs']} | {row['collisions']} | {row['visible_mean']:.1f}% |")
    stats["flights"], stats["by_primary"] = flights, by_primary

    fig, ax = plt.subplots(figsize=(8, 3.9))
    for f in flights:
        ax.bar(f["seed"], f["max_x_m"], width=0.62, color=color[f["primary"]], edgecolor="white", linewidth=2)
        ax.text(f["seed"], f["max_x_m"] + 1.2, f"{f['max_x_m']:.0f}", ha="center", va="bottom", fontsize=8, color=TEXT2)
    for x, name in ((19, "low beam"), (77, "course end")):
        ax.axhline(x, color=TEXT2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.text(1.005, x, name, fontsize=8, color=TEXT2, ha="left", va="center",
                transform=ax.get_yaxis_transform(), clip_on=False)
    ax.set_xticks([f["seed"] for f in flights])
    ax.set_xticklabels([f"seed {f['seed']}\n{short(f['primary'])}" for f in flights], fontsize=7.5)
    ax.set_ylim(0, 88)
    ax.set_xlim(-0.6, len(flights) - 0.4)
    style(ax, "Furthest point reached per seed, by which judge flew", ylabel="metres along the course")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color[j]) for j in judges]
    ax.legend(handles, judges, frameon=False, fontsize=8, loc="upper center", ncol=len(judges),
              bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(os.path.join(a.figs, "flights.png"), dpi=160)
    plt.close(fig)

    # ---------- paired judgments ----------
    rows = []                                       # one per exchange answered by every judge
    for d in seeds:
        for e in d["exchanges"]:
            ans = e["answers"]
            if not all(j in ans and ok(ans[j]) for j in judges):
                continue
            obs = e["request"]["state"]["observed"]
            r = {"seed": d["seed"], "primary": d["primary"], "kind": scene_kind(obs), "obs": obs}
            for j in judges:
                A = ans[j]["response"]["answers"]
                r[j] = {"m": A["maneuver"]["choice"], "conf": A["maneuver"]["confidence"],
                        "probs": A["maneuver"]["probabilities"], "risk": A["risk"]["score"],
                        "lost": A["target_truly_lost"]["noul"], "lat": ans[j]["elapsed_s"],
                        "tokens": ans[j]["response"].get("usage", {}).get("input_tokens", 0)}
            rows.append(r)
    total = sum(len(d["exchanges"]) for d in seeds)
    print(f"\n{len(rows)} of {total} requests were answered by all {len(judges)} judges.\n")
    stats["paired_requests"], stats["requests"] = len(rows), total

    print("## Maneuver agreement with Jev\n")
    print("| judge | agrees with Jev | 95% CI | Jev's own probability for that judge's pick, median (when they disagree) |")
    print("|---|---|---|---|")
    def matches(sub, j, ref="jev"):
        return sum(r[j]["m"] == r[ref]["m"] for r in sub)

    agree = {}
    for j in others:
        k = matches(rows, j)
        lo, hi = wilson(k, len(rows))
        dis = [r["jev"]["probs"].get(r[j]["m"], 0.0) for r in rows if r[j]["m"] != r["jev"]["m"]]
        agree[j] = {"agree": k, "n": len(rows), "rate": k / len(rows), "ci": [lo, hi],
                    "jev_p_of_pick_when_disagree_median": statistics.median(dis) if dis else None}
        print(f"| {j} | {k}/{len(rows)} = {k / len(rows):.0%} | {lo:.0%}-{hi:.0%} | "
              f"{statistics.median(dis):.2f} |" if dis else f"| {j} | {k}/{len(rows)} | | |")
    if len(others) == 2:
        k = matches(rows, others[0], others[1])
        print(f"\nThe two local models agree with each other on {k}/{len(rows)} = {k / len(rows):.0%}.")
        stats["local_vs_local_agree"] = k / len(rows)
    stats["agreement"] = agree

    print("\n### Agreement with Jev by situation\n")
    kinds = sorted({r["kind"][0] for r in rows}) + sorted({r["kind"][1] for r in rows})
    print("| situation | requests | " + " | ".join(others) + " |")
    print("|---|---|" + "---|" * len(others))
    by_kind = {}
    for kd in kinds:
        sub = [r for r in rows if kd in r["kind"]]
        cells = []
        for j in others:
            k = matches(sub, j)
            cells.append(f"{k / len(sub):.0%}")
            by_kind.setdefault(kd, {})[j] = k / len(sub)
        print(f"| {kd} | {len(sub)} | " + " | ".join(cells) + " |")
    print("\n### Agreement with Jev by which judge was flying\n")
    print("| flying | requests | " + " | ".join(others) + " |")
    print("|---|---|" + "---|" * len(others))
    for p in judges:
        sub = [r for r in rows if r["primary"] == p]
        if sub:
            print(f"| {p} | {len(sub)} | " + " | ".join(
                f"{matches(sub, j) / len(sub):.0%}" for j in others) + " |")
    stats["agreement_by_situation"] = by_kind

    # maneuver distribution
    print("\n## How often each judge picks each maneuver\n")
    print("| maneuver | " + " | ".join(judges) + " |")
    print("|---|" + "---|" * len(judges))
    dist = {j: Counter(r[j]["m"] for r in rows) for j in judges}
    for mv in MANEUVERS:
        print(f"| {mv} | " + " | ".join(f"{dist[j][mv]} ({dist[j][mv] / len(rows):.0%})" for j in judges) + " |")
    stats["maneuver_counts"] = {j: dict(dist[j]) for j in judges}

    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.8 / len(judges)
    for i, j in enumerate(judges):
        xs = [k + (i - (len(judges) - 1) / 2) * w for k in range(len(MANEUVERS))]
        ys = [100 * dist[j][mv] / len(rows) for mv in MANEUVERS]
        ax.bar(xs, ys, width=w * 0.92, color=color[j], label=j, edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(MANEUVERS)))
    ax.set_xticklabels(MANEUVERS, fontsize=9)
    style(ax, "Maneuver chosen, share of the same requests", ylabel="% of requests")
    ax.legend(frameon=False, fontsize=8, ncol=len(judges), loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(a.figs, "maneuvers.png"), dpi=160)
    plt.close(fig)

    # confusion matrices
    fig, axes = plt.subplots(1, len(others), figsize=(4.4 * len(others), 4.1))
    axes = axes if len(others) > 1 else [axes]
    conf = {}
    for ax, j in zip(axes, others):
        M = [[sum(1 for r in rows if r["jev"]["m"] == a_ and r[j]["m"] == b_) for b_ in MANEUVERS] for a_ in MANEUVERS]
        conf[j] = M
        mx = max(max(row) for row in M) or 1
        ax.imshow(M, cmap=ListedColormap(SEQ), vmin=0, vmax=mx)
        for y in range(len(MANEUVERS)):
            for x in range(len(MANEUVERS)):
                if M[y][x]:
                    ax.text(x, y, M[y][x], ha="center", va="center", fontsize=8,
                            color="white" if M[y][x] > 0.55 * mx else TEXT)
        ax.set_xticks(range(len(MANEUVERS)))
        ax.set_xticklabels(MANEUVERS, rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(len(MANEUVERS)))
        ax.set_yticklabels(MANEUVERS, fontsize=8)
        ax.set_xlabel(f"{j} chose", color=TEXT2, fontsize=9)
        ax.set_ylabel("Jev chose", color=TEXT2, fontsize=9)
        ax.set_title(f"Jev vs {j}", color=TEXT, fontsize=11, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors=TEXT2, length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(a.figs, "confusion.png"), dpi=160)
    plt.close(fig)
    stats["confusion"] = {"labels": MANEUVERS, **conf}

    # risk and lost: scatter + correlation
    print("\n## Risk and target-lost answers compared with Jev\n")
    print("| judge | risk: correlation with Jev | risk: mean abs. difference (0-2 scale) | "
          "target lost: correlation | target lost: mean abs. difference | target lost: same side of 0.5 (`really_lost`) |")
    print("|---|---|---|---|---|---|")
    fig, axes = plt.subplots(2, len(others), figsize=(4.2 * len(others), 7.4))
    if len(others) == 1:
        axes = [[axes[0]], [axes[1]]]
    cmp = {}
    for c, j in enumerate(others):
        jr, lr = [r["jev"]["risk"] for r in rows], [r[j]["risk"] for r in rows]
        jl, ll = [r["jev"]["lost"] for r in rows], [r[j]["lost"] for r in rows]
        side = sum((x >= 0.5) == (y >= 0.5) for x, y in zip(jl, ll)) / len(rows)
        cmp[j] = {"risk_r": pearson(jr, lr), "risk_mad": statistics.fmean(abs(x - y) for x, y in zip(jr, lr)),
                  "lost_r": pearson(jl, ll), "lost_mad": statistics.fmean(abs(x - y) for x, y in zip(jl, ll)),
                  "lost_same_side": side}
        print(f"| {j} | {cmp[j]['risk_r']:.2f} | {cmp[j]['risk_mad']:.2f} | {cmp[j]['lost_r']:.2f} | "
              f"{cmp[j]['lost_mad']:.2f} | {side:.0%} |")
        for rr, (xs, ys, name, lim) in enumerate(((jr, lr, "risk score", 2.0), (jl, ll, "P(target truly lost)", 1.0))):
            ax = axes[rr][c]
            ax.plot([0, lim], [0, lim], color=TEXT2, linewidth=0.8, linestyle=(0, (3, 3)))
            ax.scatter(xs, ys, s=22, color=color[j], alpha=0.45, edgecolors="white", linewidths=0.6)
            ax.set_xlim(-0.05 * lim, 1.05 * lim)
            ax.set_ylim(-0.05 * lim, 1.05 * lim)
            ax.grid(axis="x", color=GRID, linewidth=0.8)
            style(ax, f"{name}: {j}", xlabel="Jev", ylabel=j)
            ax.text(0.02 * lim, 0.97 * lim, f"r = {pearson(xs, ys):.2f}", fontsize=9, color=TEXT, va="top")
    fig.tight_layout()
    fig.savefig(os.path.join(a.figs, "risk_lost.png"), dpi=160)
    plt.close(fig)
    stats["score_comparison"] = cmp

    # confidence
    print("\n## Confidence of the maneuver answer\n")
    print("| judge | top-probability median | share of answers with top probability ≥ 0.99 |")
    print("|---|---|---|")
    confs, tops_by = {}, {}
    for j in judges:
        tops = tops_by[j] = [max(r[j]["probs"].values()) for r in rows]
        confs[j] = {"median_top_p": statistics.median(tops), "share_ge_099": sum(t >= 0.99 for t in tops) / len(tops)}
        print(f"| {j} | {confs[j]['median_top_p']:.2f} | {confs[j]['share_ge_099']:.0%} |")
    stats["confidence"] = confs
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bins = [i / 20 for i in range(4, 21)]
    for j in judges:
        ax.hist(tops_by[j], bins=bins, histtype="step", linewidth=2, color=color[j], label=j)
    style(ax, "How sure each judge is of its maneuver (top probability)", xlabel="top probability",
          ylabel="requests")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.figs, "confidence.png"), dpi=160)
    plt.close(fig)

    # latency
    print("\n## Latency per judgment\n")
    print("Measured at the shadow server for the same requests, all judges asked in parallel. "
          "Jev includes the internet round trip; the local models include the LAN hop to the llama.cpp host.\n")
    print("| judge | median | p90 | max |")
    print("|---|---|---|---|")
    lats = {}
    for j in judges:
        xs = [r[j]["lat"] for r in rows]
        lats[j] = {"median": statistics.median(xs), "p90": pct(xs, 0.9), "max": max(xs)}
        print(f"| {j} | {lats[j]['median']:.3f} s | {lats[j]['p90']:.3f} s | {lats[j]['max']:.3f} s |")
    stats["latency"] = lats
    fig, ax = plt.subplots(figsize=(8, 2.9))
    data = [[r[j]["lat"] for r in rows] for j in judges]
    bp = ax.boxplot(data, orientation="horizontal", widths=0.5, patch_artist=True, showfliers=True,
                    medianprops={"color": "white", "linewidth": 2},
                    flierprops={"marker": "o", "markersize": 4, "markerfacecolor": TEXT2, "markeredgecolor": "white"})
    for patch, j in zip(bp["boxes"], judges):
        patch.set_facecolor(color[j])
        patch.set_edgecolor(color[j])
    ax.set_yticks(range(1, len(judges) + 1))
    ax.set_yticklabels(judges, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.2, 0.5, 1, 1.5, 2, 5, 10, 20])
    ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "1.5", "2", "5", "10", "20"])
    ax.axvline(1.5, color=TEXT2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.text(1.55, len(judges) + 0.35, "stale after 1.5 s", fontsize=8, color=TEXT2, ha="left")
    style(ax, "Seconds per judgment (3 questions), log scale", xlabel="seconds")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.figs, "latency.png"), dpi=160)
    plt.close(fig)

    # the decision that matters: fully blocked with clear air above
    print("\n## The low-beam decision\n")
    beam = [r for r in rows if r["obs"]["sectors_blocked"] == 5 and
            r["obs"]["free_ahead_above_m"] > 2 * max(r["obs"]["free_ahead_level_m"], 0.1)]
    print(f"Requests where all five sectors were blocked and there was at least twice as much room above "
          f"as straight ahead: {len(beam)}.\n")
    print("| judge | chose climb | chose something else |")
    print("|---|---|---|")
    climb = {}
    for j in judges:
        k = sum(r[j]["m"] == "climb" for r in beam)
        climb[j] = {"climb": k, "n": len(beam)}
        others_c = Counter(r[j]["m"] for r in beam if r[j]["m"] != "climb")
        print(f"| {j} | {k}/{len(beam)} | {dict(others_c) or '-'} |")
    stats["beam_decision"] = climb

    # cost
    jev_tokens = sum(r["jev"]["tokens"] for r in rows)
    stats["jev_cost"] = {"input_tokens": jev_tokens, "usd": jev_tokens * PRICE_PER_INPUT_TOKEN}
    print(f"\nJev input tokens over the paired requests: {jev_tokens:,} = ${jev_tokens * PRICE_PER_INPUT_TOKEN:.4f}.")

    # self-consistency
    sc_path = os.path.join(a.data, "self_consistency.json")
    if os.path.exists(sc_path):
        sc = json.load(open(sc_path))
        print(f"\n## Self-consistency ({len(sc['scenes'])} scenes, each asked {sc['repeats']} times)\n")
        print("| judge | scenes where every repeat picked the same maneuver | risk spread (mean std. dev.) |")
        print("|---|---|---|")
        selfc = {}
        for j in sc["judges"]:
            same, sds = 0, []
            for s in sc["scenes"]:
                good = [x["response"]["answers"] for x in s[j] if x["status"] == 200]
                if not good:
                    continue
                same += len({g["maneuver"]["choice"] for g in good}) == 1
                rs = [g["risk"]["score"] for g in good]
                sds.append(statistics.pstdev(rs) if len(rs) > 1 else 0.0)
            selfc[j] = {"stable": same, "n": len(sc["scenes"]), "risk_sd": statistics.fmean(sds) if sds else None}
            print(f"| {j} | {same}/{len(sc['scenes'])} | {selfc[j]['risk_sd']:.3f} |")
        stats["self_consistency"] = selfc

    json.dump(stats, open(os.path.join(a.data, "shadow_stats.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
