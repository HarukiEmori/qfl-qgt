#!/usr/bin/env python
"""Record the description of a Nexus device at the time of a campaign.

The script reads the public description of the device from Quantinuum Nexus (number of qubits, gate set,
connectivity, and the parameters of the error model of an emulator or the error rates of the hardware) and
writes it, with the date, to ``results/<name>/device-info.json``.  It submits nothing.  Requires ``qnx login``.

    python scripts/nexus_device_info.py --device reimei-E --name demonstration-reimei-E
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def describe(device: str) -> dict:
    import qnexus as qnx

    df = qnx.devices.get_all().df()
    rows = df[df["device_name"].astype(str) == device]
    if len(rows) == 0:
        raise SystemExit(f"device {device} not found")
    info = rows.iloc[0]["backend_info"]
    misc = dict(info.misc)
    out = dict(device=device, backend=str(info.name), backend_version=str(info.version), n_qubits=int(info.n_nodes),
               gate_set=sorted(str(g).replace("OpType.", "") for g in info.gate_set),
               read_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
    for key in ("system_type", "connectivity", "n_gate_zones", "max_n_shots", "noise_specs", "benchmarks", "emulator"):
        if key in misc:
            out[key] = misc[key]
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="reimei-E")
    ap.add_argument("--also", nargs="*", default=["reimei"], help="further devices whose description is stored with it")
    ap.add_argument("--name", required=True, help="campaign folder in results/")
    a = ap.parse_args(argv)
    out = dict(devices=[describe(d) for d in [a.device] + list(a.also)])
    path = os.path.join(ROOT, "results", a.name, "device-info.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))
    print("written", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
