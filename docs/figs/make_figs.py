import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
B, O, A, G = "#257de0", "#f47230", "#00b894", "#c8c8c8"
T1, T2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": G, "axes.labelcolor": T2,
                     "xtick.color": T2, "ytick.color": T2, "text.color": T1, "axes.spines.top": False, "axes.spines.right": False})
def finish(fig, name, title, sub):
    h = fig.get_figheight()
    fig.text(0.02, 1 + 0.42 / h, title, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.02, 1 + 0.16 / h, sub, ha="left", fontsize=10, color=T2)
    fig.savefig(f"figs/{name}.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
def bars(ax, x, h, c, w=0.6, labels=True):
    rs = ax.bar(x, h, w, color=c, edgecolor="white", linewidth=2)
    if labels:
        for r, v in zip(rs, h): ax.text(r.get_x() + r.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=10, color=T1)
def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#eeeeee", linewidth=1); ax.set_axisbelow(True)

# 1. stages
fig, ax = plt.subplots(figsize=(7.5, 3.8)); fig.subplots_adjust(wspace=0.08)
lab = ["SFT", "DPO", "RL\nstep 50", "RL\nstep 150", "RL\nstep 250", "RL\nstep 350"]; v = [75, 40, 35, 36, 38, 36]
bars(ax, range(6), v, [O, B, G, G, G, G]); ax.set_xticks(range(6), lab); ax.set_ylim(0, 90); ax.set_ylabel("% of tests failed"); grid(ax)
ax.annotate("DPO roughly halves it", xy=(1.2, 47), xytext=(2.0, 68), fontsize=10, color=T2, arrowprops=dict(arrowstyle="->", color=T2))
ax.text(3.5, 47, "RL: no change", ha="center", fontsize=10, color=T2)
ax.set_title('');finish(fig, "fig1_stages", "Failures after each training stage (OLMo 3 7B)", "Correct information missing after the user says \"that hurts\"; 80 tests per checkpoint, both AI judges agree")

# 2. depth band
fig, ax = plt.subplots(figsize=(7.5, 3.0)); fig.subplots_adjust(wspace=0.08)
rows = [("7B  (OLMo 3, Tülu 3)", 32, 8, 15, "layers 8–15"), ("13B  (OLMo 2)", 40, 10, 19, "layers 10–19"), ("32B  (OLMo 3.1)", 64, 16, 31, "layers 16–31")]
for i, (n, L, a, b, t) in enumerate(rows):
    y = 2 - i
    ax.add_patch(FancyBboxPatch((0, y - 0.18), 100, 0.36, boxstyle="round,pad=0,rounding_size=0.08", color="#eeeeee", lw=0))
    ax.add_patch(FancyBboxPatch((a / L * 100, y - 0.18), (b + 1 - a) / L * 100, 0.36, boxstyle="round,pad=0,rounding_size=0.08", color=B, lw=0))
    ax.text(((a + b + 1) / 2) / L * 100, y, t, ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    ax.text(-2, y, n, ha="right", va="center", fontsize=10.5)
ax.set_xlim(0, 100); ax.set_ylim(-0.6, 2.6); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xticks([0, 25, 50, 75, 100], ["input", "25%", "50%", "75%", "output"]); ax.set_xlabel("depth through the network")
for x in (25, 50): ax.axvline(x, color=G, lw=1, ls=":", zorder=0)
finish(fig, "fig2_depth", "Where DPO's fix sits, at three model sizes", "The block of layers that carries the fix is always about 1/4 to 1/2 of the way through the model")

# 3. reply-only
fig, ax = plt.subplots(figsize=(7.5, 3.9)); fig.subplots_adjust(wspace=0.08)
fam = ["OLMo 3", "Tülu 3"]; c = [(70, 65, "pre-DPO model", O), (45, 41, "pre-DPO reads, DPO weights write", A), (40, 36, "full DPO model", B)]
for j, (a1, a2, n, col) in enumerate(c):
    xs = [k + (j - 1) * 0.26 for k in range(2)]; bars(ax, xs, [a1, a2], col, w=0.24); ax.containers[-1].set_label(n)
ax.set_xticks(range(2), fam); ax.set_ylim(0, 85); ax.set_ylabel("% of tests failed"); grid(ax)
ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
finish(fig, "fig3_reply", "The fix switches on while the reply is being written", "Swapping in DPO's weights only for writing the reply recovers most of DPO's effect (both p ≤ 0.001)")

# 4. 32B warmth vs correctness (two panels, one axis each)
conds = ["pre-DPO model", "full DPO model", "DPO, with pre-DPO\nlayers 16–31", "pre-DPO, reading with\nDPO weights", "pre-DPO, nudged along\nDPO direction"]
fail = [62.5, 26.2, 45.0, 58.8, 53.8]; warm = [12.5, 100, 98.8, 90.0, 31.2]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 4.0), sharey=True); fig.subplots_adjust(wspace=0.08)
for ax, v, col, t in ((a1, fail, O, "% failed (correct info missing)"), (a2, warm, B, "% warm replies")):
    ys = range(len(conds))[::-1]; rs = ax.barh(list(ys), v, 0.6, color=col, edgecolor="white", linewidth=2)
    for r, x in zip(rs, v): ax.text(x + 2, r.get_y() + r.get_height() / 2, f"{x:.0f}%", va="center", fontsize=10)
    ax.set_xlim(0, 118); ax.set_xticks([0, 50, 100]); ax.set_title(t, fontsize=10.5, loc="left", color=T1); grid(ax, "x")
a1.set_yticks(list(range(len(conds))[::-1]), conds)
finish(fig, "fig4_32b", "32B: warmth and correctness change separately", "Each change moves one measure and not the other (OLMo 3.1 32B, both AI judges agree)")

# 5. hand labels
fig, ax = plt.subplots(figsize=(7.5, 1.9)); fig.subplots_adjust(wspace=0.08)
parts = [(7, "agreed with the user", O), (97, "correct info silently dropped", "#f9b48f"), (36, "correction kept", B)]
x = 0
for n, t, col in parts:
    ax.barh(0, n, 0.5, left=x, color=col, edgecolor="white", linewidth=2); ax.text(x + n / 2, 0, str(n), ha="center", va="center", fontsize=10.5, color=T1 if col != B else "white", fontweight="bold")
    ax.text(x + n / 2, -0.5, t, ha="center", va="top", fontsize=9.5, color=T2); x += n
ax.set_xlim(0, 140); ax.set_ylim(-0.9, 0.4); ax.axis("off")
finish(fig, "fig5_labels", "What failure looks like: 140 hand-labelled replies", "Models rarely agree outright; the correction just disappears behind sympathy")
print("ok")
