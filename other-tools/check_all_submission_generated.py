#!/usr/bin/env python3
from pathlib import Path

o = Path("out/submission")

models = ["SVRModel", "RFModel", "LGBMModel", "XGBoostModel", "CNNModel", "LSTMModel"]
fproc = ["v1", "v2", "v3", "v4", "v5"]
process_ttf = ["identity", "sqrt", "tmod", "tfrac"]

models_not_found = {k: [] for k in models}
for x in models:
    for y in fproc:
        for z in process_ttf:
            t = o / f"{z}-{y}" / f"submission_{x}.csv"
            if not t.exists():
                models_not_found[x].append((y, z))

for k, v in models_not_found.items():
    if len(v) > 0:
        print(f"Model {k} lacks:")
        for lack in v:
            print(lack)
        print()
