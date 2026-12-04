#!/usr/bin/env python3
"""Ad-hoc throughput probe for an OpenAI-compatible chat server (streaming).
Measures: single-stream decode tok/s, cold prefill tok/s at ~8k prompt, aggregate decode tok/s at N parallel streams.
Usage: tput.py BASE_URL MODEL [--ctk JSON] [--extra JSON]"""
import sys, json, time, random, threading, statistics, argparse, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("model")
ap.add_argument("--extra", default="{}")           # extra body fields (e.g. reasoning_effort)
ap.add_argument("--streams", default="1,4,8")
ap.add_argument("--maxtok", type=int, default=256)
ap.add_argument("--prefill-words", type=int, default=5200)  # ~8k tokens
ap.add_argument("--reps", type=int, default=3)
a = ap.parse_args()
extra = json.loads(a.extra)

def req(messages, max_tokens, temperature=0.0):
    body = dict(model=a.model, messages=messages, max_tokens=max_tokens, temperature=temperature, stream=True,
                stream_options={"include_usage": True}, **extra)
    r = urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    t0 = time.time(); tfirst = None; tlast = None; usage = None; n_chunks = 0
    with urllib.request.urlopen(r, timeout=900) as resp:
        for line in resp:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            ch = d.get("choices") or []
            if ch:
                dl = ch[0].get("delta", {})
                if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                    now = time.time()
                    if tfirst is None: tfirst = now
                    tlast = now; n_chunks += 1
    return dict(t0=t0, tfirst=tfirst, tlast=tlast, usage=usage or {}, end=time.time())

PROMPT_DECODE = [{"role": "user", "content": "Write a detailed, step-by-step explanation of how a hash map works, including collisions, resizing and complexity. Be thorough and long."}]

def uniq_prompt(seed, words):
    rnd = random.Random(seed)
    vocab = ["alpha","river","stone","quantum","market","violet","engine","harbor","signal","thread","garden","lattice","copper","winter","summit","ribbon","beacon","candle","meadow","orbit"]
    txt = " ".join(rnd.choice(vocab) + str(rnd.randint(0, 9999)) for _ in range(words))
    return [{"role": "user", "content": "Here is a long noisy log. Reply with the single word OK.\n\n" + txt}]

def decode_rate(r):
    n = r["usage"].get("completion_tokens", 0)
    if r["tfirst"] is None or r["tlast"] is None or r["tlast"] == r["tfirst"]: return 0.0, n
    return (n - 1) / (r["tlast"] - r["tfirst"]), n

out = {}
req(PROMPT_DECODE, 16)  # warm-up
# single-stream decode
rs = []
for i in range(a.reps):
    r = req(PROMPT_DECODE, a.maxtok); rs.append(decode_rate(r)[0])
out["decode_single_tok_s"] = round(statistics.median(rs), 1); out["decode_single_runs"] = [round(x, 1) for x in rs]
# prefill ~8k cold (unique prompts)
pf = []; ptoks = 0
for i in range(a.reps):
    r = req(uniq_prompt(random.randint(0, 10**9), a.prefill_words), 1)
    ptoks = r["usage"].get("prompt_tokens", 0)
    ttft = (r["tfirst"] or r["end"]) - r["t0"]
    pf.append(ptoks / ttft)
out["prefill_prompt_tokens"] = ptoks; out["prefill_tok_s"] = round(statistics.median(pf), 0); out["prefill_runs"] = [round(x) for x in pf]
# parallel aggregate decode
for n in [int(x) for x in a.streams.split(",") if x and int(x) > 1]:
    aggs = []
    for rep in range(max(1, a.reps - 1)):
        res = [None] * n
        def w(i): res[i] = req(PROMPT_DECODE[:1] if i % 2 == 0 else [{"role": "user", "content": f"Variant {i}: explain in depth how a B-tree database index works, with insertions, splits and range scans. Be thorough and long."}], a.maxtok)
        th = [threading.Thread(target=w, args=(i,)) for i in range(n)]
        t0 = time.time(); [t.start() for t in th]; [t.join() for t in th]
        toks = sum(r["usage"].get("completion_tokens", 0) for r in res)
        wall = max(r["end"] for r in res) - t0
        # aggregate = sum of per-stream decode rates (as in sparkDash) and tokens/wall
        agg = sum(decode_rate(r)[0] for r in res)
        aggs.append((agg, toks / wall))
    out[f"parallel_{n}"] = dict(sum_stream_decode_tok_s=round(statistics.median(x[0] for x in aggs), 1),
                                tokens_over_wall_tok_s=round(statistics.median(x[1] for x in aggs), 1))
print(json.dumps(out, indent=1))
