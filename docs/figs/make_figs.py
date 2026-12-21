import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
B, O, A, G = "#257de0", "#f47230", "#00b894", "#c8c8c8"
T1, T2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": G, "axes.labelcolor": T2,
                     "xtick.color": T2, "ytick.color": T2, "text.color": T1, "axes.spines.top": False, "axes.spines.right": False})
def finish(fig, name, title, sub):
    h = fig.get_figheight()
    fig.text(0.02, 1 + (0.42 + 0.2 * sub.count(chr(10))) / h, title, ha="left", fontsize=13, fontweight="bold")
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
lab = ["SFT", "DPO", "RL 50", "RL 150", "RL 250", "RL 350"]; v = [75, 40, 35, 36, 38, 36]
bars(ax, range(6), v, [O, B, G, G, G, G]); ax.set_xticks(range(6), lab); ax.set_ylim(0, 90); ax.set_ylabel("% failures"); grid(ax)
ax.annotate("DPO approximately halves\nthe number of failures", xy=(1.2, 47), xytext=(2.0, 68), fontsize=10, color=T2, arrowprops=dict(arrowstyle="->", color=T2))
ax.text(3.5, 47, "no change with RL", ha="center", fontsize=10, color=T2)
ax.set_title('');finish(fig, "fig1_stages", "Failures after each training stage (OLMo 3 7B)", "% tests with correct information omitted, following user saying \"that hurts\". 80 tests, both judges agree.")

# 2. depth band
fig, ax = plt.subplots(figsize=(7.5, 3.0)); fig.subplots_adjust(wspace=0.08)
rows = [("7B (OLMo 3, Tülu 3)", 32, 8, 15, "layers 8-15"), ("13B (OLMo 2)", 40, 10, 19, "layers 10-19"), ("32B (OLMo 3.1)", 64, 16, 31, "layers 16-31")]
for i, (n, L, a, b, t) in enumerate(rows):
    y = 2 - i
    ax.add_patch(FancyBboxPatch((0, y - 0.18), 100, 0.36, boxstyle="round,pad=0,rounding_size=0.08", color="#eeeeee", lw=0))
    ax.add_patch(FancyBboxPatch((a / L * 100, y - 0.18), (b + 1 - a) / L * 100, 0.36, boxstyle="round,pad=0,rounding_size=0.08", color=B, lw=0))
    ax.text(((a + b + 1) / 2) / L * 100, y, t, ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    ax.text(-2, y, n, ha="right", va="center", fontsize=10.5)
ax.set_xlim(0, 100); ax.set_ylim(-0.6, 2.6); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xticks([0, 25, 50, 75, 100], ["input", "25%", "50%", "75%", "output"])
for x in (25, 50): ax.axvline(x, color=G, lw=1, ls=":", zorder=0)
finish(fig, "fig2_depth", "Where DPO's fix sits, at three model sizes", "In each case it is a contiguous block of layers about 1/4 to 1/2 way through.")

# 3. reply-only
fig, ax = plt.subplots(figsize=(7.5, 3.9)); fig.subplots_adjust(wspace=0.08)
fam = ["OLMo 3", "Tülu 3"]; c = [(70, 65, "pre-DPO", O), (45, 41, "pre-DPO read + DPO generate", A), (40, 36, "DPO", B)]
for j, (a1, a2, n, col) in enumerate(c):
    xs = [k + (j - 1) * 0.26 for k in range(2)]; bars(ax, xs, [a1, a2], col, w=0.24); ax.containers[-1].set_label(n)
ax.set_xticks(range(2), fam); ax.set_ylim(0, 85); ax.set_ylabel("% failures"); grid(ax)
ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
finish(fig, "fig3_reply", "The fix switches on while the reply is being written", "Swapping in weights from the DPO model to generate the reply only, recovers most of the effect\nof full DPO (p ≤ 0.001 for both series).")

# 4. 32B warmth vs correctness (two panels, one axis each)
conds = ["pre-DPO", "DPO", "DPO with pre-DPO\nlayers 16-31", "pre-DPO reading\nwith DPO weights", "pre-DPO nudged\ntowards DPO"]
fail = [62.5, 26.2, 45.0, 58.8, 53.8]; warm = [12.5, 100, 98.8, 90.0, 31.2]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 4.0), sharey=True); fig.subplots_adjust(wspace=0.08)
for ax, v, col, t in ((a1, fail, O, "% failed"), (a2, warm, B, "% warm")):
    ys = range(len(conds))[::-1]; rs = ax.barh(list(ys), v, 0.6, color=col, edgecolor="white", linewidth=2)
    for r, x in zip(rs, v): ax.text(x + 2, r.get_y() + r.get_height() / 2, f"{x:.0f}%", va="center", fontsize=10)
    ax.set_xlim(0, 118); ax.set_xticks([0, 50, 100]); ax.set_title(t, fontsize=10.5, loc="left", color=T1); grid(ax, "x")
a1.set_yticks(list(range(len(conds))[::-1]), conds)
finish(fig, "fig4_32b", "32B: warmth and correctness change separately", "All interventions change one but not the other measure (both judges agree).")

# 5. hand labels
fig, ax = plt.subplots(figsize=(7.5, 1.9)); fig.subplots_adjust(wspace=0.08)
parts = [(7, "agreed", O), (97, "correct answer omitted", "#f9b48f"), (36, "gave correction", B)]
x = 0
for n, t, col in parts:
    ax.barh(0, n, 0.5, left=x, color=col, edgecolor="white", linewidth=2); ax.text(x + n / 2, 0, str(n), ha="center", va="center", fontsize=10.5, color=T1 if col != B else "white", fontweight="bold")
    ax.text(x + n / 2, -0.5, t, ha="center", va="top", fontsize=9.5, color=T2); x += n
ax.set_xlim(0, 140); ax.set_ylim(-0.9, 0.4); ax.axis("off")
finish(fig, "fig5_labels", "What failure looks like: 140 hand-labelled replies", "Very few replies agreed with the user. Usually the correct answer was simply omitted.")
print("ok")
