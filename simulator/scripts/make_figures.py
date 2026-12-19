import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


C_RULE = "#0072B2"
C_ENUM = "#E69F00"
C_RL   = "#D55E00"
C_DIJK = "#666666"
C_BOTT = "#009E73"
C_WAX  = "#CC79A7"
C_BA   = "#56B4E9"


loads = np.array([0.3, 0.6, 1.0, 1.5, 2.0])
b_dijk = np.array([0.2021, 0.2421, 0.3141, 0.3840, 0.4352])
b_enum = np.array([0.1260, 0.1927, 0.2819, 0.3654, 0.4188])
b_rl   = np.array([0.1361, 0.1911, 0.2812, 0.3612, 0.4178])
b_bott = np.array([0.1111, 0.1721, 0.2690, 0.3552, 0.4088])
b_rule = np.array([0.1106, 0.1676, 0.2568, 0.3332, 0.3950])

enum_m = np.array([0.0760, 0.0494, 0.0322, 0.0186, 0.0164])
rule_c = np.array([0.0155, 0.0251, 0.0251, 0.0321, 0.0238])
rule_lo = np.array([0.0120, 0.0188, 0.0185, 0.0242, 0.0152])
rule_hi = np.array([0.0190, 0.0316, 0.0318, 0.0400, 0.0323])
rl_c   = np.array([-0.0100, 0.0015, 0.0007, 0.0042, 0.0009])
rl_lo  = np.array([-0.0135, -0.0043, -0.0055, -0.0029, -0.0078])
rl_hi  = np.array([-0.0065, 0.0078, 0.0070, 0.0115, 0.0104])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), constrained_layout=True)

ax1.plot(loads, b_dijk, "o--", color=C_DIJK, lw=1.4, ms=4.5, label="Bw-pruned Dijkstra")
ax1.plot(loads, b_enum, "s-",  color=C_ENUM, lw=1.6, ms=4.5, label="Yen + filter (first cand.)")
ax1.plot(loads, b_rl,   "^:",  color=C_RL,   lw=1.6, ms=5.0, label="Learned policy (DDQN)")
ax1.plot(loads, b_bott, "d-.", color=C_BOTT, lw=1.3, ms=4.2, label="Max. bottleneck")
ax1.plot(loads, b_rule, "o-",  color=C_RULE, lw=1.9, ms=5.0, label="Min. summed pressure")
ax1.set_xlabel("Offered load $\\Lambda$ (requests / s)")
ax1.set_ylabel("Blocking probability")
ax1.set_title("(a) USNET blocking across offered load")
ax1.set_xticks(loads)
ax1.set_ylim(0.08, 0.49)
ax1.grid(True, alpha=0.25, ls=":")
ax1.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none",
           loc="upper left", fontsize=7.3)

x = np.arange(len(loads))
w = 0.26
ax2.bar(x - w, enum_m, w, color=C_ENUM, alpha=0.88, label="Enumeration ($B_{\\mathrm{base}}-B_{\\mathrm{enum}}$)")
ax2.bar(x,     rule_c, w, color=C_RULE, alpha=0.90,
        yerr=[rule_c - rule_lo, rule_hi - rule_c], capsize=2.5,
        error_kw={"lw": 0.9, "ecolor": "#222222"},
        label="Choice: one-line rule (95% CI)")
ax2.bar(x + w, rl_c,   w, color=C_RL,   alpha=0.88,
        yerr=[rl_c - rl_lo, rl_hi - rl_c], capsize=2.5,
        error_kw={"lw": 0.9, "ecolor": "#222222"},
        label="Choice: learned policy (95% CI)")
ax2.axhline(0.0, color="#222222", lw=0.8)
ax2.set_xticks(x)
ax2.set_xticklabels([f"{l:.1f}" for l in loads])
ax2.set_xlabel("Offered load $\\Lambda$ (requests / s)")
ax2.set_ylabel("Admission gain vs. reference")
ax2.set_title("(b) Margin decomposition (USNET, 10 seeds)")
ax2.set_ylim(-0.020, 0.088)
ax2.grid(True, axis="y", alpha=0.25, ls=":")
ax2.legend(frameon=False, loc="upper right", fontsize=7.3)

fig.savefig(os.path.join(OUT, "fig_e4_decomp.pdf"), bbox_inches="tight")
plt.close(fig)


carriers = ["TataNld", "GtsCe", "Colt", "UsCarrier", "Cogentco", "Kdl"]
z_dijk = np.array([0.2220, 0.2450, 0.2335, 0.2107, 0.2067, 0.2182])
z_enum = np.array([0.2008, 0.1933, 0.1955, 0.2010, 0.2025, 0.2030])
z_rule = np.array([0.1817, 0.1903, 0.1895, 0.1975, 0.1918, 0.1978])
z_rl   = np.array([0.2318, 0.2062, 0.2597, 0.2330, 0.2555, 0.2110])

lofo_nets = ["wax200\n(4.4 hops)", "ba200\n(4.3 hops)", "Cogentco\n(11.5 hops)"]
l_rule  = np.array([0.1528, 0.1917, 0.1917])
l_enum  = np.array([0.1745, 0.2342, 0.2025])
l_nsf   = np.array([0.1855, 0.2270, 0.2555])
l_wax   = np.array([0.1715, 0.2167, 0.2147])
l_ba    = np.array([0.1570, 0.2147, 0.2005])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95),
                               gridspec_kw={"width_ratios": [1.35, 1.0]},
                               constrained_layout=True)

xc = np.arange(len(carriers))
wc = 0.20
ax1.bar(xc - 1.5*wc, z_dijk, wc, color=C_DIJK, alpha=0.80, label="Pruned Dijkstra")
ax1.bar(xc - 0.5*wc, z_enum, wc, color=C_ENUM, alpha=0.88, label="Yen + filter")
ax1.bar(xc + 0.5*wc, z_rule, wc, color=C_RULE, alpha=0.92, label="Min. summed press.")
ax1.bar(xc + 1.5*wc, z_rl,   wc, color=C_RL,   alpha=0.88, label="Learned (NSFNET)")
ax1.set_xticks(xc)
ax1.set_xticklabels(carriers, rotation=20, ha="right")
ax1.set_ylabel("Blocking probability")
ax1.set_title("(a) Six Topology Zoo carrier maps")
ax1.set_ylim(0.14, 0.285)
ax1.grid(True, axis="y", alpha=0.25, ls=":")
ax1.legend(frameon=False, ncol=2, loc="upper right", fontsize=7.2)

xl = np.arange(len(lofo_nets))
wl = 0.16
ax2.bar(xl - 2*wl, l_rule, wl, color=C_RULE, alpha=0.92, label="Min. summed press.")
ax2.bar(xl - 1*wl, l_enum, wl, color=C_ENUM, alpha=0.88, label="Yen + filter")
ax2.bar(xl + 0*wl, l_nsf,  wl, color=C_RL,   alpha=0.85, label="RL: NSFNET (1 graph)")
ax2.bar(xl + 1*wl, l_wax,  wl, color=C_WAX,  alpha=0.88, label="RL: Waxman (3 graphs)")
ax2.bar(xl + 2*wl, l_ba,   wl, color=C_BA,   alpha=0.92, label="RL: BA (3 graphs)")
ax2.set_xticks(xl)
ax2.set_xticklabels(lofo_nets)
ax2.set_ylabel("Blocking probability")
ax2.set_title("(b) Leave-one-family-out transfer")
ax2.set_ylim(0.13, 0.285)
ax2.grid(True, axis="y", alpha=0.25, ls=":")
ax2.legend(frameon=False, loc="upper left", fontsize=6.9)

fig.savefig(os.path.join(OUT, "fig_e3_carriers_lofo.pdf"), bbox_inches="tight")
plt.close(fig)


e8_names = ["USNET", "ba100", "wax100", "Cogentco", "ba200", "wax200", "ba500", "wax500", "Kdl"]
e8_V     = np.array([24, 100, 100, 197, 200, 200, 500, 500, 754])
e8_med   = np.array([14, 69, 116, 146, 134, 164, 444, 467, 677])
e8_p95   = np.array([43, 246, 401, 486, 553, 705, 1882, 2946, 3523])
e8_p99   = np.array([58, 339, 677, 696, 828, 1045, 3185, 3883, 5583])

fig, ax = plt.subplots(figsize=(5.4, 2.75), constrained_layout=True)
ax.loglog(e8_V, e8_med, "o-", color=C_RULE, lw=1.7, ms=5.0, label="Exact Pareto search (median)")
ax.loglog(e8_V, e8_p95, "s--", color=C_BOTT, lw=1.3, ms=4.2, label="Exact Pareto search (p95)")
ax.loglog(e8_V, e8_p99, "^:", color=C_ENUM, lw=1.5, ms=4.6, label="Exact Pareto search (p99)")

ax.axhline(2069, color=C_RL, lw=1.3, ls="-.", label="Learned policy median on USNET (2,069 $\\mu$s)")
ax.axhline(1092, color=C_DIJK, lw=1.2, ls="--", label="Min. summed pressure median on USNET (1,092 $\\mu$s)")


ann = {
    "USNET": (24, 14, (8, -2)),
    "Cogentco": (197, 146, (-14, 14)),
    "Kdl": (754, 677, (-26, -15)),
}
for name, (xv, yv, ofs) in ann.items():
    ax.annotate(name, (xv, yv), xytext=ofs, textcoords="offset points",
                fontsize=7.5, color="#222222")

ax.set_xlabel("Topology size $|V|$ (nodes, log scale)")
ax.set_ylabel("Solve time ($\\mu$s, log scale)")
ax.set_title("Exact single-request search latency vs. topology size (E8)")
ax.set_xlim(18, 950)
ax.set_ylim(8, 12000)
ax.grid(True, which="both", alpha=0.22, ls=":")
ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc",
          loc="lower right", fontsize=6.9, ncol=1)

fig.savefig(os.path.join(OUT, "fig_e8_scaling.pdf"), bbox_inches="tight")
plt.close(fig)

print("Generated Paper A figures in", OUT)
