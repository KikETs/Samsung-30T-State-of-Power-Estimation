"""Tables for the advisor feedback of 2026-12-07.
C.2: drive-cycle replay (M2) on one basis for every update rule: steps that updated the scale, steps that tested the
     request (demand reached a positive request), exceedances on tested steps and on all steps, clamp engagement on all
     steps, and median utilisation. Ranges over kappa in {0.5, 1, 2} and holding times L in {10, 30} s (200 seeds each,
     seed means).
C.3: alternative online rules (M3), mean absolute deviation from the target over the sweep on the benchmark cells and
     on S5, and the outcome at tau = 5 %.
usage: python make_tables.py <project root>"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent
A = ROOT / "outputs/analysis_20261204"

# ---------------------------------------------------------------- C.2
m2 = pd.read_csv(A / "M2_censored_feedback/summary.csv")
m2 = m2[m2.L.isin([10, 30])]
RULES = [("FIXED", "Fixed scale, no update"),
         ("FULL", "Reference indicator, every step"),
         ("NAIVE", "Clamp signal, every step"),
         ("GATE", "Tested steps only (Section~2.6)"),
         ("GATE_C", "Tested steps or clamp events")]
COLS = [("update_share_mean", 100), ("tested_share_mean", 100), ("exceed_on_tested_pct_mean", 1),
        ("request_exceed_pct_mean", 1), ("clamp_pct_mean", 1), ("median_util_pct_mean", 1)]


def rng(v):
    lo, hi = round(v.min(), 1), round(v.max(), 1)
    return f"{lo:.1f}" if lo == hi else f"{lo:.1f}--{hi:.1f}"


rows, csv = [], []
for key, name in RULES:
    g = m2[m2.rule == key]
    assert len(g) == 6, key
    vals = [rng(g[c] * f) for c, f in COLS]
    rows.append(" & ".join([name] + vals) + r" \\")
    csv.append([key] + [f"{(g[c] * f).min():.4f}" for c, f in COLS] + [f"{(g[c] * f).max():.4f}" for c, f in COLS])
tex = r"""\begin{table}[width=\linewidth,cols=7,pos=htbp]
\caption{Update rules of the online scale adaptation under drive-cycle demand, all on the same basis.}\label{tbl:drive}
\footnotesize
\begin{tabular*}{\tblwidth}{@{} LCCCCCC @{}}
\toprule
Update rule & \makecell{Updating\\steps (\%)} & \makecell{Tested\\steps (\%)} & \makecell{Exceedances,\\tested steps (\%)} & \makecell{Exceedances,\\all steps (\%)} & \makecell{Clamp,\\all steps (\%)} & \makecell{Median\\util. (\%)} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\par\smallskip{\footnotesize\raggedright Ranges over demand factors $\kappa$ of 0.5, 1, and 2 and holding times $L$ of 10 and 30 steps of 1\,s, each the mean of 200 seeds. A step tested the request when the demand reached a positive request, $d_j \ge p_j > 0$, and only at such steps can the limiter intervene. Exceedance: $p_j > y$; clamp: $\min(d_j, p_j) > y$.\par}
\end{table}
"""
(OUT / "TC2_drive.tex").write_text(tex, encoding="utf-8")
pd.DataFrame(csv, columns=["rule"] + [f"{c}_min" for c, _ in COLS] + [f"{c}_max" for c, _ in COLS]).to_csv(OUT / "TC2_drive.csv", index=False)
print(tex)

# ---------------------------------------------------------------- C.3
m3 = pd.read_csv(A / "M3_online_alternatives/summary.csv")
NAMES = [("EQ1", "Eq.~(1), log scale", "Indicator"),
         ("LIN", "Step on the scale", "Indicator"),
         ("ABS", "Additive margin", "Indicator"),
         ("DECAY", "Decreasing step size", "Indicator"),
         ("DTACI", "Dynamically tuned ACI", "Past references"),
         ("WIN", "Moving quantile, 30 ratios", "Past references"),
         ("WIN10", "Moving quantile, every tenth reference", "Past references"),
         ("FIXED", "Fixed scale", "--")]
b = m3[m3.data == "benchmark"].set_index("rule"); s = m3[m3.data == "S5"].set_index("rule")
rows = []
for k, name, info in NAMES:
    rb, rs = b.loc[k], s.loc[k]
    rows.append(" & ".join([name, info, f"{rb.mean_abs_dev_pp:.2f}", f"{rs.mean_abs_dev_pp:.2f}",
                            f"{rb.exceed_pct_tau5:.2f}", f"{rb.median_util_pct_tau5:.2f}", f"{int(rb.joint_tau5)}/15",
                            f"{rs.exceed_pct_tau5:.2f}", f"{rs.median_util_pct_tau5:.2f}"]) + r" \\")
tex3 = r"""\begin{table}[width=\linewidth,cols=9,pos=htbp]
\caption{Mean absolute deviation of the realised exceedance rate from the target and outcomes at $\tau = 5$\,\% for the online calibration rules on the benchmark cells and S5.}\label{tbl:rules}
\footnotesize
\begin{tabular*}{\tblwidth}{@{} LLCCCCCCC @{}}
\toprule
 & & \multicolumn{2}{c}{\makecell{Mean absolute\\deviation (points)}} & \multicolumn{3}{c}{Benchmark cells, $\tau = 5$\,\%} & \multicolumn{2}{c}{S5, $\tau = 5$\,\%} \\
\cmidrule(l{4pt}r{4pt}){3-4} \cmidrule(l{4pt}r{4pt}){5-7} \cmidrule(l{4pt}){8-9}
Rule & Feedback & Benchmark & S5 & \makecell{Exceed.\\(\%)} & \makecell{Median\\util. (\%)} & \makecell{Util.\\\& exc.} & \makecell{Exceed.\\(\%)} & \makecell{Median\\util. (\%)} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\par\smallskip{\footnotesize\raggedright Deviations are averaged over the 81 targets from 0 to 20\,\% on the benchmark cells and over the targets from 0 to 20\,\% in steps of 1.25\,\% on S5. Indicator: the rule uses only the exceedance indicator; past references: it uses the reference values of earlier queries.\par}
\end{table}
"""
(OUT / "TC3_rules.tex").write_text(tex3, encoding="utf-8")
print(tex3)
