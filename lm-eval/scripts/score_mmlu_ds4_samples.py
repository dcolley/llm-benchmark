#!/usr/bin/env python3
"""Score mmlu_llama_ds4 from lm-eval samples_*.jsonl, optionally on the first N docs per subject
(identical to `lm-eval --limit N`, which takes the first N docs of every subtask).
Usage: score_mmlu_ds4_samples.py SAMPLES_DIR [--limit N] [--json]"""
import argparse, glob, json, math, os, re, collections
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--json", action="store_true")
a = ap.parse_args()
task_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "custom_tasks", "mmlu_llama_ds4")
dom = {}
for f in glob.glob(os.path.join(task_dir, "mmlu_ds4_*.yaml")):
    t = open(f).read()
    name = re.search(r"^task: (\S+)", t, re.M).group(1)
    dom[name] = re.search(r"^group_alias: (.+)$", t, re.M).group(1).strip() if "group_alias" in t else None
# domain from the tag (stem/other/humanities/social_sciences)
for f in glob.glob(os.path.join(task_dir, "mmlu_ds4_*.yaml")):
    t = open(f).read()
    name = re.search(r"^task: (\S+)", t, re.M).group(1)
    dom[name] = re.search(r"^tag: mmlu_llama_ds4_(\w+?)_tasks", t, re.M).group(1)
tot = collections.Counter(); ok = collections.Counter(); inv = collections.Counter()
for f in glob.glob(os.path.join(a.dir, "samples_*.jsonl")):
    task = re.search(r"samples_(mmlu_llama_ds4_.+?)_20\d\d-", os.path.basename(f)).group(1)
    for l in open(f):
        d = json.loads(l)
        if a.limit and d["doc_id"] >= a.limit: continue
        for k in (dom[task], "ALL"):
            tot[k] += 1; ok[k] += int(d["exact_match"]); inv[k] += d["filtered_resps"][0] == "[invalid]"
out = {}
for k in ["ALL", "humanities", "other", "social_sciences", "stem"]:
    n = tot[k]; p = ok[k] / n
    out[k] = dict(n=n, acc=round(100 * p, 2), stderr=round(100 * math.sqrt(p * (1 - p) / (n - 1)), 2), invalid=inv[k])
print(json.dumps(out, indent=1) if a.json else "\n".join(f"{k:16s} n={v['n']:5d} {v['acc']:6.2f}% ± {v['stderr']:.2f}  invalid={v['invalid']}" for k, v in out.items()))
