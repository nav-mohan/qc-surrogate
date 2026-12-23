"""qcsurrogate.preprocess.split tests.

    python -m pytest tests/test_split.py                          synthetic batch (no data needed)
    python tests/test_split.py OLD_SPLIT_JSON BATCH [...]         the same meshes per part as the old split.json
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcsurrogate.preprocess import split as sp  # noqa: E402
from test_io import make_mesh, write_bin  # noqa: E402

TYPES = ("compact", "disc", "platelet", "random")


def make_batch(root, n_per_type=10, changed=("mesh_platelet_3",)):
    """a batch directory with generator_output.csv and tiny meshes; meshes in `changed` switch a node to nonlocal"""
    rows = []
    for ct in TYPES:
        for k in range(n_per_type):
            name = f"mesh_{ct}_{k}"
            d = os.path.join(root, name)
            os.makedirs(d)
            _, _, snap = make_mesh(d)
            if name in changed:
                snap = {**snap, "nonlocal": np.ones_like(snap["nonlocal"])}
                write_bin(os.path.join(d, "tension_step0003.bin"), {"numnp": 7, "static_file": "mesh_static.bin"}, snap)
            rows.append(dict(project=name, cluster_type=ct))
    with open(os.path.join(root, "generator_output.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["project", "cluster_type"])
        w.writeheader()
        w.writerows(rows)


def test_split(tmp_path):
    root = str(tmp_path / "raw")
    os.makedirs(os.path.join(root, "batch"))
    make_batch(os.path.join(root, "batch"))
    s = sp.build(["batch"], str(tmp_path / "out"), jobs=2, root=root)
    meshes = [d for p in sp.PARTS for d in s[p]]
    assert len(meshes) == len(set(meshes)) == 39                     # whole meshes, one part each; 1 dropped
    assert [x["mesh"].split("/")[-1] for x in s["dropped"]] == ["mesh_platelet_3"]
    for ct in TYPES:                                                  # stratified: 8 / 1 / 1 of each type's 10
        n = [sum(v["cluster_type"] == ct for v in s[p].values()) for p in ("train", "val", "test")]
        assert sum(n) == (9 if ct == "platelet" else 10) and (ct == "platelet" or n == [8, 1, 1])
    assert all(len(v["snapshots"]) == 2 for p in sp.PARTS for v in s[p].values())
    assert all(not os.path.isabs(d) and d.startswith("batch/") for d in meshes)          # relative paths only
    assert {f for p in sp.PARTS for v in s[p].values() for f, _, _, _ in v["snapshots"]} == \
        {"init_step0000.bin", "tension_step0003.bin"}
    with open(tmp_path / "out" / "split.json") as fh:
        assert json.load(fh)["train"].keys() == s["train"].keys()
    h = sp.build(["batch"], str(tmp_path / "out_h"), holdout=("platelet",), jobs=2, root=root)
    assert {v["cluster_type"] for v in h["ood"].values()} == {"platelet"} and not s["ood"]
    for p in ("train", "val", "test"):                                 # the other types split exactly as before
        assert {d for d, v in s[p].items() if v["cluster_type"] != "platelet"} == set(h[p])


def compare_with_old(old_json, batches):
    """meshes compared by their last two path components (BATCH/MESH): the old file stored them as given"""
    with open(old_json) as fh:
        old = json.load(fh)
    key = lambda d: "/".join(os.path.normpath(d).split(os.sep)[-2:])
    parts = sp.assign(sp.find_meshes(batches), old["seed"], tuple(old["frac"]))
    dropped = {key(x["mesh"]) for x in old.get("nlcheck", {}).get("dropped", [])}
    for p in ("train", "val", "test"):
        new, ref = {key(d) for d, _ in parts[p]} - dropped, {key(d) for d in old[p]}
        print(f"{p:5s}: old {len(ref)} meshes, new {len(new)}: " + ("identical" if new == ref else "DIFFER"))
        assert new == ref


if __name__ == "__main__":
    compare_with_old(sys.argv[1], sys.argv[2:])
