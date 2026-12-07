"""Extract 1 Hz cell power (discharge positive) from the 25 degC Mixed1-8 drive cycles of the Samsung INR21700-30T dataset."""
import glob
import os

import numpy as np
import pandas as pd

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "raw", "Mendeley", "25degC")
out = []
for f in sorted(glob.glob(os.path.join(SRC, "*_Mixed*.csv"))):
    with open(f, encoding="latin-1") as fh:
        lines = fh.readlines()
    hdr = next(i for i, l in enumerate(lines) if l.startswith("Time Stamp"))
    d = pd.read_csv(f, skiprows=[*range(hdr), hdr + 1], encoding="latin-1")
    d = d[d["Status"].astype(str).str.strip() == "TABLE"]
    t = pd.to_timedelta(d["Prog Time"].astype(str).str.strip()).dt.total_seconds().to_numpy()
    p = (-d["Voltage"].astype(float) * d["Current"].astype(float)).to_numpy()
    tg = np.arange(np.ceil(t.min()), np.floor(t.max()))
    pg = np.interp(tg, t, p)
    tag = os.path.basename(f).split("_")[1].replace(".csv", "")
    out.append(pd.DataFrame({"cycle": tag, "t_s": tg - tg[0], "P_W": np.round(pg, 4)}))
    print(tag, len(tg), "s", "P range", round(pg.min(), 2), round(pg.max(), 2))
pd.concat(out).to_csv("/tmp/drive_power_25C.csv", index=False)
