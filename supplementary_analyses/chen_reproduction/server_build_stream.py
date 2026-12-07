"""Rebuild the RPCWBY stream cache of the Chen reproduction into a scratch folder (the original tree is only read)."""
import os
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2] / "experiments/unseen_cell_sop_20260914"
CACHE = Path(__file__).resolve().parent / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(EXP / "mamba_v211")); sys.path.insert(0, str(EXP)); os.chdir(EXP / "mamba_v211")
import build_rpcwby_stream_v211 as BR

BR.OUT = CACHE
print("functions:", [k for k in dir(BR) if not k.startswith("_")][:30], flush=True)
BR.main()
print(sorted(p.name for p in CACHE.iterdir()))
