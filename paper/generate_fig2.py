import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.6,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 6.6,
    "axes.spines.top": False,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.08), dpi=300)
fig.subplots_adjust(wspace=0.25, left=0.065, right=0.94, top=0.88, bottom=0.15)

c_static = "#64748B"
c_hunyuan = "#D97706"
c_malladi = "#7C3AED"
c_tsum = "#DC2626"
c_b1 = "#0D9488"
c_rc = "#184E9E"
c_dyn12 = "#0284C7"

st_prose = [2.3083, 2.2936, 2.2868, 2.2848, 2.2875]
st_forget = [0.0005, 0.0269, 0.0568, 0.0891, 0.1612]
st_lbls = ["0.25×", "0.50×", "0.75×", "1.00×", "1.50×"]

ax1.plot(st_prose, st_forget, "-o", color=c_static, lw=1.6, ms=5.0,
         label="Static NorMuon (0.25×–1.5×)")
offsets = {
    "0.25×": (-0.0078, 0.0020),
    "0.50×": (0.0014, -0.0035),
    "0.75×": (0.0015, -0.0035),
    "1.00×": (0.0015, 0.0020),
    "1.50×": (0.0016, -0.0030),
}
for x, y, lb in zip(st_prose, st_forget, st_lbls):
    dx, dy = offsets[lb]
    ax1.annotate(lb, (x, y), xytext=(x + dx, y + dy), fontsize=7.1, color="#334155")

ax1.scatter([2.2919, 2.2896], [0.0701, 0.0740], marker="^", s=46, color=c_hunyuan, zorder=5,
            label="Hunyuan Static Exp-LR")

ax1.scatter([2.2720, 2.2815], [0.0914, 0.0808], marker="s", s=42, color=c_malladi, zorder=5,
            label="Malladi / Hunyuan+Malladi")
ax1.annotate("Malladi κ=2", (2.2720, 0.0914), xytext=(2.2728, 0.0990), fontsize=7.0, color=c_malladi)

ax1.scatter([2.2721, 2.2696], [0.0784, 0.1343], marker="x", s=46, lw=1.6, color=c_tsum, zorder=5,
            label="Token-Sum (1× / +√Δτ)")

ax1.scatter([2.2675, 2.2686], [0.0414, 0.0452], marker="D", s=50, color=c_b1, zorder=6,
            label="Dynamic β₁ / Clock (μ≡1)")
ax1.annotate("β₁-Clock (All 2.2175)", (2.2675, 0.0414), xytext=(2.2550, 0.0110),
             fontsize=7.3, fontweight="bold", color=c_b1,
             arrowprops=dict(arrowstyle="->", lw=0.75, color=c_b1))

ax1.scatter([2.2595], [0.0740], marker="*", s=135, color=c_rc, zorder=7,
            label="Canonical RC-Muon (+√Δτ)")
ax1.annotate("RC-Muon\n(Best Prose 2.2595)", (2.2595, 0.0740), xytext=(2.2544, 0.1110),
             fontsize=7.2, fontweight="bold", color=c_rc,
             arrowprops=dict(arrowstyle="->", lw=0.75, color=c_rc))

ax1.axvline(2.2848, ls="--", lw=0.9, color="#94A3B8", alpha=0.8)
ax1.text(2.2860, 0.124, "Static Prose Floor\n(2.2848)", fontsize=6.9, color="#475569")

ax1.set_xlim(2.253, 2.314)
ax1.set_ylim(-0.008, 0.236)
ax1.set_xlabel("Target Prose Validation BPB ↓ (Lower = Better Adaptation)")
ax1.set_ylabel("Unseen-Crate Code Forgetting ΔBPB ↓")
ax1.set_title("(a) Suite 3 Sparse MoE: 5-Seed 2D Pareto Frontier", fontweight="bold")
ax1.grid(True, ls=":", lw=0.6, alpha=0.55)
ax1.legend(loc="upper left", ncol=2, fontsize=6.5, columnspacing=0.8, handletextpad=0.4,
           frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1")

mb = np.array([3.30, 19.66, 39.32, 58.98, 78.64, 98.30])
# Seed-1 [1s] reference curves
bpb_oracle_s1 = np.array([2.4284, 1.9398, 1.8115, 1.7291, 1.6749, 1.6458])
bpb_dyn12_s1  = np.array([2.5240, 1.8306, 1.7106, 1.6280, 1.5509, 1.5150])

# 3-Seed paired arrays (Seeds 1..3: init=42..44, stream=20261214..20261216)
mal_3s = np.array([
    [2.43460576, 1.87298788, 1.75923358, 1.67986479, 1.62626717, 1.60103254],
    [2.43418837, 1.87150228, 1.74927060, 1.66673363, 1.58845805, 1.55541929],
    [2.41086534, 1.87771017, 1.75205282, 1.67765160, 1.59377442, 1.56129853],
])
can_3s = np.array([
    [2.51440000, 1.84510000, 1.72610000, 1.64040000, 1.55460000, 1.52011427],
    [2.44940894, 1.83763322, 1.71199197, 1.60435326, 1.52039711, 1.49144386],
    [2.43558505, 1.84087826, 1.69585981, 1.59767824, 1.52280487, 1.49377720],
])

mal_mean = mal_3s.mean(axis=0)
mal_sd   = mal_3s.std(axis=0, ddof=1)
can_mean = can_3s.mean(axis=0)
can_sd   = can_3s.std(axis=0, ddof=1)

ax2_lr = ax2.twinx()
mb_dense = np.linspace(0.0, 98.30, 300)
frac_d = mb_dense / 98.30
lr_rel = np.where(
    frac_d < 0.03,
    np.maximum(frac_d / 0.03, 0.10),
    0.02 + 0.98 * 0.5 * (1.0 + np.cos(np.pi * np.clip((frac_d - 0.03) / 0.97, 0.0, 1.0)))
)
ax2_lr.plot(mb_dense, lr_rel, ls="--", lw=1.0, color="#94A3B8", alpha=0.55)
ax2_lr.set_ylabel("Normalized Cosine LR (→ 0.02× floor)", color="#64748B", fontsize=7.8)
ax2_lr.tick_params(axis="y", labelcolor="#64748B", labelsize=7.5)
ax2_lr.set_ylim(0.0, 1.14)
ax2_lr.spines["top"].set_visible(False)

l1, = ax2.plot(mb, bpb_oracle_s1, "-o", color=c_static, lw=1.45, ms=4.3, alpha=0.9,
               label="NorMuon Static Oracle 2.5× [1s] (1.6458)")

ax2.fill_between(mb, mal_mean - mal_sd, mal_mean + mal_sd, color=c_malladi, alpha=0.16, zorder=3)
l2, = ax2.plot(mb, mal_mean, "-s", color=c_malladi, lw=1.85, ms=4.6, zorder=5,
               label="Malladi Static Mean-Δτ=3.0 [3s] (1.5726±0.0248)")

ax2.fill_between(mb, can_mean - can_sd, can_mean + can_sd, color=c_rc, alpha=0.18, zorder=4)
l3, = ax2.plot(mb, can_mean, "-*", color=c_rc, lw=2.25, ms=7.4, zorder=7,
               label="Canonical RC-Muon [3s] (1.5018±0.0159)")

l4, = ax2.plot(mb, bpb_dyn12_s1, "--D", color=c_dyn12, lw=1.25, ms=3.8, alpha=0.84, zorder=6,
               label="1D+2D Dynamic Abl. [1s] (1.5150 vs S1 1.5201)")

ax2.annotate("3-Seed Canonical vs Malladi:\nΔ = −0.0708 BPB (p = 0.0053, 3/3)",
             xy=(98.30, 1.5018), xytext=(37.0, 1.375),
             fontsize=7.15, fontweight="bold", color=c_rc,
             arrowprops=dict(arrowstyle="->", lw=0.85, color=c_rc))

ax2.axvline(3.28, ls=":", lw=0.9, color="#64748B", alpha=0.8)
ax2.text(5.2, 2.555, "1× Warmup\n(3.30 MB)", fontsize=6.9, color="#475569", va="top")

ax2.set_xlim(0.0, 103.0)
ax2.set_ylim(1.34, 2.63)
ax2.set_xlabel("Training Stream Processed (MB) [30× Horizon, 4,000 Updates]")
ax2.set_ylabel("Held-Out Validation BPB (All Domains) ↓")
ax2.set_title("(b) Suite 4 66.52M Byte-LM: 3-Seed 98.3 MB Cosine Decay", fontweight="bold")
ax2.grid(True, ls=":", lw=0.6, alpha=0.55)
ax2.legend(handles=[l1, l2, l3, l4], loc="upper right", fontsize=6.35, frameon=True,
           facecolor="white", framealpha=0.94, edgecolor="#CBD5E1")

out_dir = os.environ.get("FIG_OUT_DIR", ".")
os.makedirs(out_dir, exist_ok=True)
out_pdf = os.path.join(out_dir, "fig_suite4_long_pareto.pdf")
fig.savefig(out_pdf, bbox_inches="tight")
print("Saved:", os.path.abspath(out_pdf))
