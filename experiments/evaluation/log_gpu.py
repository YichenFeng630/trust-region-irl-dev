"""Add a job's GPU metrics (nvidia-smi samples, written by gpu_monitor_start in scripts/slurm/common.sh) to its W&B run.

The run is resumed (as final_eval.py does) and gets:
  summary  gpu/name, gpu/uuid, gpu/count (GPUs seen by the job: must be 1), gpu/memory_total_MiB, gpu/peak_memory_used_MiB,
           gpu/peak_memory_frac, gpu/mean_memory_used_MiB, gpu/mean_utilization_pct, gpu/mean_power_W, gpu/max_temperature_C,
           gpu/samples, gpu/sample_interval_s, gpu/duration_h
  plot     gpu/memory_used_over_time (GiB over hours since the job start; at most 2,000 points)
  file     the full CSV (gpu_metrics.csv)
W&B's own system monitor (system.gpu.0.*) samples every ~10 s; this one every 5 s with exact peak values from nvidia-smi.

    python experiments/evaluation/log_gpu.py --csv logs/<run>_<job>.gpu.csv --wandb-run-id ID --wandb-project P --wandb-entity E
"""
import argparse
import csv
import os
import shutil
import tempfile
from datetime import datetime


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):   # "[N/A]", "[Not Supported]"
        return None


def read(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f, skipinitialspace=True):
            try:
                t = datetime.strptime(r["timestamp"].strip(), "%Y/%m/%d %H:%M:%S.%f")
            except (ValueError, AttributeError, KeyError):
                continue
            rows.append({"t": t, "uuid": r["uuid"].strip(), "name": r["name"].strip(), "mem": num(r["memory_used_MiB"]),
                         "total": num(r["memory_total_MiB"]), "util": num(r["utilization_pct"]), "power": num(r["power_W"]),
                         "temp": num(r["temperature_C"])})
    return rows


def summarize(rows):
    uuids = sorted({r["uuid"] for r in rows})
    gpu = [r for r in rows if r["uuid"] == uuids[0]]   # one GPU per job (Slurm); gpu/count records how many were seen
    t0 = gpu[0]["t"]
    mean = lambda k: (lambda v: sum(v) / len(v) if v else None)([r[k] for r in gpu if r[k] is not None])
    peak = max(r["mem"] for r in gpu if r["mem"] is not None)
    total = gpu[0]["total"]
    dt = [(b["t"] - a["t"]).total_seconds() for a, b in zip(gpu, gpu[1:])]
    s = {"gpu/name": gpu[0]["name"], "gpu/uuid": uuids[0], "gpu/count": len(uuids), "gpu/memory_total_MiB": total,
         "gpu/peak_memory_used_MiB": peak, "gpu/peak_memory_frac": peak / total if total else None,
         "gpu/mean_memory_used_MiB": mean("mem"), "gpu/mean_utilization_pct": mean("util"), "gpu/mean_power_W": mean("power"),
         "gpu/max_temperature_C": max((r["temp"] for r in gpu if r["temp"] is not None), default=None), "gpu/samples": len(gpu),
         "gpu/sample_interval_s": sorted(dt)[len(dt) // 2] if dt else None, "gpu/duration_h": (gpu[-1]["t"] - t0).total_seconds() / 3600}
    series = [((r["t"] - t0).total_seconds() / 3600, r["mem"] / 1024) for r in gpu if r["mem"] is not None]
    step = max(1, len(series) // 2000)
    return s, series[::step]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--wandb-run-id", required=True)
    p.add_argument("--wandb-project", required=True)
    p.add_argument("--wandb-entity", required=True)
    args = p.parse_args()
    rows = read(args.csv)
    if not rows:
        print(f"[log_gpu] no nvidia-smi samples in {args.csv}")
        return
    s, series = summarize(rows)
    print("[log_gpu] " + " | ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()))
    if s["gpu/count"] != 1:
        print(f"[log_gpu] WARNING the job saw {s['gpu/count']} GPUs; metrics are those of {s['gpu/uuid']}")

    import wandb
    run = wandb.init(entity=args.wandb_entity, project=args.wandb_project, id=args.wandb_run_id, resume="allow")
    run.summary.update(s)
    table = wandb.Table(data=[[h, g] for h, g in series], columns=["time_h", "memory_used_GiB"])
    run.log({"gpu/memory_used_over_time": wandb.plot.line(table, "time_h", "memory_used_GiB", title="GPU memory used (nvidia-smi)")})
    tmp = tempfile.mkdtemp()
    shutil.copy(args.csv, os.path.join(tmp, "gpu_metrics.csv"))
    run.save(os.path.join(tmp, "gpu_metrics.csv"), base_path=tmp, policy="now")
    run.finish()
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
