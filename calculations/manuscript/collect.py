"""Collect all JSON results into the CSV tables used by the manuscript."""
import csv
import json
import logging
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("collect")


def load(path):
    return json.loads(Path(path).read_text())


def entries(M):
    M = np.array(M)
    return dict(total=M.sum(), ss=M[0, 0], pp=M[1, 1], dd=M[2, 2], sp=M[0, 1], ps=M[1, 0], sd=M[0, 2], ds=M[2, 0],
                other=M.sum() - np.trace(M[:3, :3]) - M[0, 1] - M[1, 0] - M[0, 2] - M[2, 0])


def write(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(ROOT / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    log.info("%s: %d rows", name, len(rows))


def one_electron(folder):
    rows, worst = [], 0.0
    for path in sorted((ROOT / folder).glob("b1-*.json")):
        d = load(path)
        key = dict(name=d["name"], method=d["method"], basis=d["basis"])
        coarse = {(b["A"], b["B"]): np.array(b["b1"]) for b in d["bonds"] if b["grid"] == "GRID"}
        for i, (p, r) in enumerate(zip(d["pairs"], d["lengths"])):
            fine = next(np.array(b["b1"]) for b in d["bonds"] if b["grid"] == "FINE" and [b["A"], b["B"]] == p)
            worst = max(worst, np.abs(fine - coarse[tuple(p)]).max())
            base = dict(key, A=p[0], B=p[1], length=r)
            rows.append(dict(base, partition="becke", **entries(fine)))
            rows.append(dict(base, partition="mulliken", **entries(d["mulliken"][i]["b1"])))
            if "odd" in d:
                rows.append(dict(base, partition="becke-out-of-plane", **entries(d["odd"][i])))
    log.info("%s: largest grid change of an entry %.1e", folder, worst)
    return rows


def correlated():
    rows = []
    for m in ("ccsd", "fci", "casscf"):
        for path in sorted((ROOT / "A-calibration").glob(f"{m}-*.json")):
            d = load(path)
            for b in d["bonds"]:
                if b["grid"] == "FINE":
                    for q in ("b1", "b2"):
                        rows.append(dict(name=d["name"], method=m, basis=d["basis"], A=b["A"], B=b["B"],
                                         quantity=q, **entries(b[q])))
    return rows


def twist():
    rows = []
    for path in sorted((ROOT / "D-twist").glob("*-*ward.json")) + sorted((ROOT / "D-twist").glob("*-reverse.json")):
        for r in load(path):
            for q in ("b1", "b2"):
                rows.append(dict(scan=path.stem, angle=r["angle"], energy=r["energy"], quantity=q, **entries(r[q])))
    return rows


def reaction():
    points = sorted((r for p in (ROOT / "E-reaction").glob("irc-*.json") for r in load(p)), key=lambda r: r["s"])
    return [dict(index=r["index"], s=r["s"], energy=r["energy"], gaussian=r["gaussian"], bond=k, A=b["A"], B=b["B"],
                 **entries(b["b1"])) for r in points for k, b in r["bonds"].items()]


def partitions():
    rows = []
    for path in sorted((ROOT / "F-partition").glob("*-cc-pv*.json")):
        d = load(path)
        for k, v in d["partitions"].items():
            for q in ("b1", "b2"):
                if q in v:
                    rows.append(dict(name=d["name"], method=d["method"], basis=d["basis"], fine=path.stem.endswith("-fine"),
                                     A=d["A"], B=d["B"], partition=k, quantity=q, **entries(v[q])))
    return rows


def plane_wave():
    return [dict(calculation=p.stem, energy=d["energy"], **entries(d["b1"]))
            for p in sorted((ROOT / "B-basis").glob("*-pbe*.json")) for d in [load(p)]]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    write("A-calibration/one-electron", one_electron("A-calibration"))
    write("A-calibration/correlated", correlated())
    write("B-basis/gaussian", one_electron("B-basis"))
    write("B-basis/plane-wave", plane_wave())
    write("C-bent/one-electron", one_electron("C-bent"))
    write("D-twist/scans", twist())
    write("E-reaction/irc", reaction())
    write("F-partition/partitions", partitions())
