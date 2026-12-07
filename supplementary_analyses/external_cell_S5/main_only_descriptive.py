"""Descriptive (post hoc, not a verdict): S5 main set only (rest >= 60 s, the benchmark's information condition), with
the adaptation run on the main rows alone in file order. Same s0 (0.89, V273 rule extended) and joint criterion.

usage: python main_only_descriptive.py <project root>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
HERE = ROOT / "outputs/analysis_20261203/K2b_external_S5"
GRID = np.round(np.arange(0.20, 1.5001, 0.01), 2)
out = []
for anchor in ("final", "first"):
    X = pd.read_csv(HERE / f"S5_rows_Ls_{anchor}.csv")
    M = X[X.set == "main"].sort_values("tkey").reset_index(drop=True)
    cen, y = M.central.to_numpy(float), M.truth.to_numpy(float)
    M["g"] = M.direction + "|" + M.temp_C.astype(str) + "|" + M.horizon_s.map(lambda h: f"{h:g}")

    def sc(req, label):
        r = req / y; e = r > 1 + 1e-9; u = np.minimum(r, 1)
        G = pd.DataFrame({"g": M.g, "e": e, "u": u}).groupby("g").agg(n=("e", "size"), k=("e", "sum"), med=("u", "median"))
        j = (G.med >= 0.8 - 1e-12) & (G.k / G.n <= 0.1 + 1e-12); s = (G.med >= 0.8 - 1e-12) & (G.k == 0)
        return dict(anchor=anchor, config=label, rows=len(M), exceed=int(e.sum()), exceed_pct=round(100 * e.mean(), 2),
                    util_pct=round(100 * np.median(u), 1), joint=int(j.sum()), strict=int(s.sum()), groups=len(G))

    def adapt(s0, tau=0.05, gamma=0.05, key=None):
        st, req = {}, []
        for i in range(len(M)):
            k = "all" if key is None else M[key].iloc[i]
            lg = st.get(k, np.log(s0)); q = np.exp(lg) * cen[i]; e = q / y[i] > 1 + 1e-9
            st[k] = float(np.clip(lg + gamma * (tau - e), np.log(0.2), np.log(1.5))); req.append(q)
        return np.array(req)

    best = max(GRID, key=lambda s: (np.mean(s * cen > y + 1e-9) <= 0.05, s))
    out += [sc(0.89 * cen, "fixed s0 0.89"), sc(adapt(0.89), "adaptive from 0.89 (main rows only)"),
            sc(adapt(0.89, key="direction"), "adaptive per direction from 0.89"),
            sc(best * cen, f"fixed hindsight {best:.2f} (uses outcomes)")]
T = pd.DataFrame(out); T.to_csv(HERE / "main_only_descriptive.csv", index=False)
print(T.to_string(index=False))
