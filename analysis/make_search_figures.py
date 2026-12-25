import statistics as st, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
from figure_style import compile_fig, STYLE
import build_search_tables as B
from build_search_tables import mean, gap, CI, SYN, CAR, FIXED, FRESH, TIMED, LOADS

LAB = {"usnet_load_0.6": "USNET", "wax200": "wax200", "ba200": "ba200", "ba500": "ba500", "wax500": "wax500", "tatanld": "TataNld",
       "gtsce": "GtsCe", "colt": "Colt", "uscarrier": "UsCarrier", "cogentco": "Cogentco", "kdl": "Kdl"}
ST = {"first": ("First feasible", "cAmber,mark=square*"), "rule_32_8": ("List rule 32/8", "cBlue,mark=*"),
      "rule_32_32": ("List rule 32/32", "cSky,mark=*"), "two_step": ("Two-step search", "cPurple,mark=triangle*"),
      "exact_inv": ("Exact search", "cTeal,mark=diamond*"), "gtn_control": ("NSFNET, original (5)", "cGray,mark=o"),
      "gtn_treatment": ("NSFNET, revised (10)", "cOrange,mark=square*"), "gtn_ba": ("BA, original (10)", "cPurple,mark=triangle*"),
      "gtn_wax": ("Waxman, original (10)", "cSky,mark=pentagon*")}


def causes():
    bars = ["first", "rule_32_8", "exact_inv"]
    body = r"\begin{tikzpicture}\begin{axis}[width=17.5cm,height=6cm," + STYLE + \
           r",legend style={legend columns=4,at={(0.5,-0.3)}},ybar stacked,bar width=9.5pt,ymin=0,ylabel={Requests blocked (\%)},xmin=-1,xmax=" + str(4 * len(FIXED) - 1) + \
           ",xtick={" + ",".join(str(4 * i + j) for i in range(len(FIXED)) for j in range(3)) + "},xticklabels={" + ",".join(["F", "R", "E"] * len(FIXED)) + \
           r"},x tick label style={font=\scriptsize},clip=false]"
    for k, lab, sty in (("impossible", "Impossible", "fill=black!25,draw=black!50"), ("load", "Load", "fill=cBlue!70,draw=cBlue!80!black"),
                        ("missed", "Missed", "fill=cOrange,draw=cOrange!80!black")):
        pts = " ".join(f"({4 * i + j},{mean('saved', c, m, k):.6f})" for i, c in enumerate(FIXED) for j, m in enumerate(bars))
        body += rf"\addplot[{sty}] coordinates {{{pts}}};\addlegendentry{{{lab}}}" + "\n"
    for i, c in enumerate(FIXED):
        body += rf"\node[font=\footnotesize,anchor=north] at (axis cs:{4 * i + 1},0) [yshift=-13pt] {{{LAB[c]}}};" + "\n"
    compile_fig(body + r"\end{axis}\end{tikzpicture}", "fig_causes")


def tradeoff():
    import csv
    with open(B.SRC / "timing.csv", newline="") as f:
        t = list(csv.DictReader(f))
    ms = lambda c, m: st.median(float(r[m]) / 1000 for r in t if r["case"] == c)
    body = r"\begin{tikzpicture}\begin{groupplot}[group style={group size=4 by 1,horizontal sep=1.05cm},width=5.3cm,height=5.6cm," + STYLE + \
           r",xmode=log,xlabel={Median time (ms)},legend style={legend columns=5,at={(-1.55,-0.3)},anchor=north}]"
    for i, c in enumerate(["usnet_load_0.6", "wax500", "cogentco", "kdl"]):
        body += rf"\nextgroupplot[title={{{LAB[c]}}}" + (r",ylabel={Blocking (\%)}" if i == 0 else "") + "]"
        pt = lambda m: f"({ms(c, m):.5f},{mean('saved', c, m):.5f})"
        series = [("List rule, $K=M=8,32,64,128$", "cBlue,mark=*", ["rule_8_8", "rule_32_32", "rule_64_64", "rule_128_128"]),
                  ("List rule 32/8", "cBlue,only marks,mark=o", ["rule_32_8"]), ("Learned (NSFNET, revised)", "cOrange,only marks,mark=square*", ["gtn_treatment"]),
                  ("Two-step search", "cPurple,only marks,mark=triangle*", ["two_step"]), ("Exact search", "cTeal,only marks,mark=diamond*,mark size=3pt", ["exact_inv"])]
        for lab, sty, ml in series:
            body += rf"\addplot[thick,mark size=2.2pt,{sty}] coordinates {{{' '.join(map(pt, ml))}}};" + (rf"\addlegendentry{{{lab}}}" if i == 3 else "") + "\n"
    compile_fig(body + r"\end{groupplot}\end{tikzpicture}", "fig_tradeoff")


def points(rows, dx, sty, lab):
    pts = " ".join(f"({x + dx:.3f},{y:.6f}) += (0,{hi - y:.6f}) -= (0,{y - lo:.6f})" for x, y, lo, hi in rows)
    return rf"\addplot[thick,mark size=1.8pt,{sty},error bars/.cd,y dir=both,y explicit] coordinates {{{pts}}};" + \
        (rf"\addlegendentry{{{lab}}}" if lab else "") + "\n"


def gain(c, m, ref="first"):
    r = CI["saved", c, m, ref]
    return -100 * r["mean"], -100 * r["interval"][1], -100 * r["interval"][0]


def learned():
    body = r"\begin{tikzpicture}\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.3cm},height=6.2cm," + STYLE + r",legend style={legend columns=6,at={(-0.12,-0.3)},anchor=north}]"
    body += r"\nextgroupplot[width=6.6cm,title={(a) USNET load sweep},xtick={0.3,0.6,1,1.5,2},xlabel={Requests per second},ylabel={Gain over first feasible (points)}]"
    for m in ("rule_32_8", "exact_inv", "gtn_control", "gtn_treatment", "gtn_ba", "gtn_wax"):
        body += points([(float(l), *gain("usnet_load_" + l, m)) for l in LOADS], 0, ST[m][1], "")
    body += r"\addplot[black!50,dashed,forget plot] coordinates {(0.2,0)(2.1,0)};"
    big = SYN + CAR
    body += r"\nextgroupplot[width=11.6cm,title={(b) Fixed larger graphs},xmin=-0.6,xmax=9.6,xtick={" + ",".join(map(str, range(10))) + "},xticklabels={" + \
            ",".join(LAB[c] for c in big) + r"},x tick label style={rotate=30,anchor=east}]"
    body += r"\addplot[black!50,dashed,forget plot] coordinates {(-0.6,0)(9.6,0)};"
    for j, m in enumerate(("rule_32_8", "exact_inv", "gtn_control", "gtn_treatment", "gtn_ba", "gtn_wax")):
        rows = [(i, *gain(c, m)) for i, c in enumerate(big) if ("saved", c, m, "first") in CI]
        body += points(rows, (j - 2.5) * .13, ST[m][1] + ",only marks", ST[m][0])
    compile_fig(body + r"\end{groupplot}\end{tikzpicture}", "fig_learned")


def fresh():
    tags = [("rule_32_8", "exact_inv", "P1: List rule 32/8 minus exact"), ("rule_32_32", "exact_inv", "P2: List rule 32/32 minus exact"),
            ("rule_32_32", "two_step", "P3: List rule 32/32 minus two-step"), ("gtn_treatment", "rule_32_8", "P4: Learned minus list rule 32/8")]
    lab = {"usnet": "USNET, new links", "wax100": "wax100", "ba100": "ba100", "wax200": "wax200", "ba200": "ba200"}
    body = r"\begin{tikzpicture}\begin{groupplot}[group style={group size=4 by 1,horizontal sep=0.45cm},width=5.2cm,height=4.8cm," + STYLE + \
           r",xmajorgrids=true,ymin=-0.6,ymax=4.6,y dir=reverse,ytick={0,1,2,3,4},xlabel={Blocking difference (points)},title style={font=\scriptsize\bfseries}]"
    for i, (m, ref, title) in enumerate(tags):
        body += rf"\nextgroupplot[title={{{title}}}," + ("yticklabels={" + ",".join("{" + lab[c] + "}" for c in FRESH) + "}" if i == 0 else "yticklabels={}") + "]"
        body += r"\addplot[black!50,dashed] coordinates {(0,-0.6)(0,4.6)};"
        for j, c in enumerate(FRESH):
            pts = " ".join(f"({v:.5f},{j - .22 - .0 * k})" for k, v in enumerate(100 * (B.cell['fresh', c, m][u]['blocking'] - B.cell['fresh', c, ref][u]['blocking']) / 100 for u in range(30) if u in B.cell['fresh', c, m]))
            body += rf"\addplot[only marks,mark=|,mark size=2pt,black!35] coordinates {{{pts}}};"
            r = CI["fresh", c, m, ref]
            x, lo, hi = 100 * r["mean"], 100 * r["interval"][0], 100 * r["interval"][1]
            body += rf"\addplot[thick,cBlue,mark=*,mark size=1.8pt,error bars/.cd,x dir=both,x explicit] coordinates {{({x:.5f},{j + .12}) += ({hi - x:.5f},0) -= ({x - lo:.5f},0)}};" + "\n"
    compile_fig(body + r"\end{groupplot}\end{tikzpicture}", "fig_new_graphs")


if __name__ == "__main__":
    causes(); learned(); fresh(); tradeoff()
