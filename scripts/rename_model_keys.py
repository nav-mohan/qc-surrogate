"""
Rename the keys cb.* to cb_mlp.* in stage1.pt files written before the rename. Run once, from the repo:

    python scripts/rename_model_keys.py runs/stage1/*/stage1.pt

Only the names change: weights, config and log stay as they are. Files that already have the new names are skipped.
Each file is replaced only after its renamed weights have loaded into CBLocalMLP.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qcsurrogate.stage1.cb_mlp import CBLocalMLP  # noqa: E402

for path in sys.argv[1:]:
    ck = torch.load(path, map_location="cpu")
    if not any(k.startswith("cb.") for k in ck["model"]):
        print(f"{path}: nothing to rename")
        continue
    ck["model"] = {"cb_mlp." + k[3:] if k.startswith("cb.") else k: v for k, v in ck["model"].items()}

    # the check: the current model class accepts every weight (raises if a name or shape does not fit)
    cfg = ck["config"]
    cb_mlp = CBLocalMLP(cfg["hidden"], cfg["form"], depth=cfg["depth"])
    cb_mlp.load_state_dict({k[len("cb_mlp."):]: v for k, v in ck["model"].items()})

    torch.save(ck, path + ".tmp")
    os.replace(path + ".tmp", path)                       # never a half-written file
    print(f"{path}: renamed {len(ck['model'])} keys")
