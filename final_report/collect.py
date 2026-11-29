"""Collect every number used by the final report and the progress report from raw run files.

Greedy (argmax) results come from the formal runs; sampled-action results come from
study/eval_sampled.sh outputs. Usage: python3 -I final_report/collect.py <out.json>
"""
import json, glob, os, statistics as st, sys
from pathlib import Path
ROOT = Path("/gpfs/scratch/th3482/projects/soundspaces_avnav/runs")
FORMAL = ROOT / "replica-5m-v1"
DIAG = ROOT / "diag-sampled-eval-v1"
HOME = Path("/gpfs/home/th3482/projects/soundspaces_avnav")
VARS = ["baseline", "vision", "audio", "memory", "training", "combined"]
SEEDS = [101, 202, 303]

def summ(eps):
    n = len(eps)
    return {
        "n": n,
        "success": 100 * sum(e["success"] for e in eps) / n,
        "spl": 100 * sum(e["spl"] for e in eps) / n,
        "sna": 100 * sum(e["sna"] for e in eps) / n,
        "dtg": sum(e["distance_to_goal"] for e in eps) / n,
        "timeout": 100 * sum(e["steps"] >= 500 for e in eps) / n,
        "failstop": 100 * sum(e["steps"] < 500 and e["success"] == 0 for e in eps) / n,
        "steps_success_median": st.median([e["steps"] for e in eps if e["success"] > 0] or [0]),
        "mean_steps": sum(e["steps"] for e in eps) / n,
        "by_scene": {sc: 100 * st.mean(e["spl"] for e in eps if e["scene"] == sc)
                     for sc in sorted({e["scene"] for e in eps})},
    }

res = json.load(open(HOME / "handoffs/LATEST/results.json"))
gpu = {}
for row in res["table"]:
    if row["split"] == "heard":
        gpu[row["variant"]] = row["allocated_gpu_hours_by_seed"]
runs = {}
for v in VARS:
    for s in SEEDS:
        d = FORMAL / f"{v}-{s}"
        r = {"variant": v, "seed": s, "gpu_hours": gpu[v][str(s)]}
        r["val"] = []
        for p in sorted(d.glob("val-*.json")):
            sm = json.load(open(p))["summary"]
            r["val"].append({"steps": int(p.name[4:13]), "spl": 100 * sm["spl"], "success": 100 * sm["success"]})
        best = json.load(open(d / "completed.json"))
        r["best_val_spl"] = 100 * best["best_spl"]
        r["best_steps"] = max(r["val"], key=lambda x: x["spl"])["steps"]
        for sp in ("heard", "unheard"):
            r[sp] = summ(json.load(open(d / f"test-{sp}/metrics.json"))["episodes"])
            dp = DIAG / f"{v}-{s}" / f"test-{sp}/metrics.json"
            if dp.is_file():
                r[sp + "_sampled"] = summ(json.load(open(dp))["episodes"])
        rows = [json.loads(l) for l in open(d / "train.jsonl")]
        curve = []
        for i in range(0, len(rows), 111):
            x = rows[i]
            if x["mean_recent_success"] is not None:
                curve.append({"steps": x["steps"], "success": 100 * x["mean_recent_success"], "stage": x["stage"]})
        tail = [x["mean_recent_success"] for x in rows[-200:] if x["mean_recent_success"] is not None]
        r["train_success_curve"] = curve
        r["train_success_end"] = 100 * st.mean(tail)
        r["entropy_end"] = st.mean(x["entropy"] for x in rows[-200:])
        r["bc_updates"] = sum(x["stage"] == "bc" for x in rows)
        r["ppo_updates"] = sum(x["stage"] == "ppo" for x in rows)
        runs[f"{v}-{s}"] = r

def agg(key_fn, vs=VARS):
    out = {}
    for v in vs:
        vals = [key_fn(runs[f"{v}-{s}"]) for s in SEEDS]
        if any(x is None for x in vals):
            continue
        out[v] = {"mean": st.mean(vals), "sd": st.stdev(vals), "by_seed": vals}
    return out

A = {}
for sp in ("heard", "unheard"):
    for m in ("success", "spl", "sna", "dtg", "timeout", "failstop"):
        A[f"{sp}.{m}"] = agg(lambda r, sp=sp, m=m: r[sp][m])
    A[f"{sp}.dspl"] = agg(lambda r, sp=sp: r[sp]["spl"] - runs[f"baseline-{r['seed']}"][sp]["spl"])
def agg_s(key_fn):
    out = {}
    for v in VARS:
        rs = [runs[f"{v}-{s}"] for s in SEEDS]
        if all(key_fn(r) is not None for r in rs):
            vals = [key_fn(r) for r in rs]
            out[v] = {"mean": st.mean(vals), "sd": st.stdev(vals), "by_seed": vals}
    return out
for sp in ("heard", "unheard"):
    for m in ("success", "spl", "sna", "dtg", "timeout", "failstop", "mean_steps"):
        A[f"sampled.{sp}.{m}"] = agg_s(lambda r, sp=sp, m=m: r.get(sp + "_sampled", {}).get(m))
    A[f"sampled.{sp}.dspl"] = agg_s(lambda r, sp=sp: (r[sp + "_sampled"]["spl"] - runs[f"baseline-{r['seed']}"][sp + "_sampled"]["spl"])
                                     if (sp + "_sampled") in r and (sp + "_sampled") in runs[f"baseline-{r['seed']}"] else None)
A["gpu"] = agg(lambda r: r["gpu_hours"])
A["train_success_end"] = agg(lambda r: r["train_success_end"])
A["best_val_spl"] = agg(lambda r: r["best_val_spl"])
# additivity residual
for sp in ("heard", "unheard"):
    resid = []
    pred = []
    for s in SEEDS:
        b = runs[f"baseline-{s}"][sp]["spl"]
        p = b + sum(runs[f"{v}-{s}"][sp]["spl"] - b for v in ("vision", "audio", "memory", "training"))
        pred.append(p)
        resid.append(runs[f"combined-{s}"][sp]["spl"] - p)
    A[f"{sp}.additive_pred"] = {"mean": st.mean(pred), "sd": st.stdev(pred), "by_seed": pred}
    A[f"{sp}.additive_resid"] = {"mean": st.mean(resid), "sd": st.stdev(resid), "by_seed": resid}
for sp in ("heard", "unheard"):
    key = sp + "_sampled"
    if all(key in runs[f"{v}-{s}"] for v in VARS for s in SEEDS):
        resid, pred = [], []
        for s in SEEDS:
            b = runs[f"baseline-{s}"][key]["spl"]
            p = b + sum(runs[f"{v}-{s}"][key]["spl"] - b for v in ("vision", "audio", "memory", "training"))
            pred.append(p)
            resid.append(runs[f"combined-{s}"][key]["spl"] - p)
        A[f"sampled.{sp}.additive_pred"] = {"mean": st.mean(pred), "sd": st.stdev(pred), "by_seed": pred}
        A[f"sampled.{sp}.additive_resid"] = {"mean": st.mean(resid), "sd": st.stdev(resid), "by_seed": resid}
        amv = [runs[f"audio-{s}"][key]["spl"] - runs[f"vision-{s}"][key]["spl"] for s in SEEDS]
        A[f"sampled.{sp}.audio_minus_vision"] = {"mean": st.mean(amv), "sd": st.stdev(amv), "by_seed": amv}
A["audio_minus_vision"] = {sp: agg(lambda r, sp=sp: r[sp]["spl"] - runs[f"vision-{r['seed']}"][sp]["spl"], ["audio"])["audio"] for sp in ("heard", "unheard")}
# sampled diagnostic (seed 101 only)
diag = {}
for v in VARS:
    r = runs[f"{v}-101"]
    if "unheard_sampled" in r or "heard_sampled" in r:
        diag[v] = {sp: {"greedy": r[sp], "sampled": r.get(sp + "_sampled")} for sp in ("heard", "unheard")}
import collections
scene_counts = dict(collections.Counter(e["scene"] for e in json.load(open(FORMAL / "baseline-101/test-unheard/metrics.json"))["episodes"]).most_common())
sanity = json.load(open(HOME / "reports/LATEST/official-sanity.json"))["summary"]
traces_path = Path(__file__).resolve().parent / "results/traces_summary.json"
traces = json.load(open(traces_path)) if traces_path.is_file() else {}
reselect = {}
RS = ROOT / "reselect-sampled-v1"
for v in VARS:
    for s in SEEDS:
        base = RS / f"{v}-{s}"
        if not base.is_dir():
            continue
        row = {}
        for ck in ("best", "last"):
            for sp in ("val", "heard", "unheard"):
                f = base / ck / f"sampled-{sp}/metrics.json"
                if f.is_file():
                    row[f"{ck}.{sp}"] = 100 * json.load(open(f))["summary"]["spl"]
        reselect[f"{v}-{s}"] = row
# Sampled-protocol checkpoint choice among the two retained checkpoints: the one
# with the higher sampled validation SPL (identical pairs need no choice).
for v in VARS:
    for s in SEEDS:
        r = runs[f"{v}-{s}"]
        rs = reselect.get(f"{v}-{s}")
        for sp in ("heard", "unheard"):
            if not rs:
                r[f"{sp}_sel"] = r.get(sp + "_sampled", {}).get("spl")
            elif "best.val" in rs and "last.val" in rs:
                use_last = rs["last.val"] > rs["best.val"]
                r[f"{sp}_sel"] = rs.get(f"last.{sp}") if use_last else r.get(sp + "_sampled", {}).get("spl")
                r["sel_checkpoint"] = "last" if use_last else "best"
            else:
                r[f"{sp}_sel"] = None
for sp in ("heard", "unheard"):
    A[f"sel.{sp}.spl"] = agg_s(lambda r, sp=sp: r.get(f"{sp}_sel"))
    A[f"sel.{sp}.dspl"] = agg_s(lambda r, sp=sp: (r[f"{sp}_sel"] - runs[f"baseline-{r['seed']}"][f"{sp}_sel"])
                                if r.get(f"{sp}_sel") is not None and runs[f"baseline-{r['seed']}"].get(f"{sp}_sel") is not None else None)
data = {"runs": runs, "agg": A, "traces": traces, "reselect": reselect, "diag_seed101": diag, "official_sanity": sanity, "scene_counts": scene_counts,
        "generated_from": {"formal_runs": str(FORMAL), "diag_runs": str(DIAG),
                           "formal_commit": "ff293140cc5237d4d8d5ca192dc21a9e9a1ef802"}}
# cross-check with Codex's published aggregate
for row in res["table"]:
    mine = A[f"{row['split']}.spl"][row["variant"]]["mean"]
    assert abs(mine - 100 * row["metrics"]["spl"]["mean"]) < 1e-9, (row["variant"], row["split"])
json.dump(data, open(sys.argv[1], "w"), indent=1)
print("ok; diag variants:", list(diag))
