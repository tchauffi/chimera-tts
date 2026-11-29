"""Build the planner's training data from the paired dataset (data/ds): segment sequences + 100 Hz targets.

usage: python scripts/prep_planner_data.py [out.pt]
Uses utterances rendered with engine defaults or randomized settings (jitter-perturbed ones are left out: their variation
is noise the planner cannot predict). Segment timelines come from re-planning each job (exporter plan_segments,
deterministic); the gaps between "/"-separated utterances become pause segments, so cumulative durations match the clock.
"""
import glob
import json
import math
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from diff_chimera.geomnet import ENGINE_NAMES
from diff_chimera.planner import CONTROL_NAMES, KINDS

PLAN = "./exporter/target/release/plan_segments"
PAUSE = "‖"
GROUP_VOWEL = {"front_rounded": "y", "open": "a", "close": "i", "schwa": "ə"}
ARTS = ["tbX", "tbY", "jaw", "lipAp", "lipProt"]


def param_vector(p: dict) -> list:
    """The planner settings (tts_probe.py's 26-parameter space) as a normalised vector (0 = engine defaults)."""
    v = [math.log(p.get("rate", 1.0)), p.get("vowel_scale", 1.0) - 1, p.get("cons_scale", 1.0) - 1, (p.get("accent", 0.14) - 0.14) / 0.08,
         (p.get("f0", 110.0) - 110.0) / 12.0, (p.get("nasal_port", 0.3) - 0.3) / 0.2]
    d = p.get("deltas", {})
    for g, vowel in GROUP_VOWEL.items():
        dv = d.get(vowel, {})
        v += [dv.get(a, 0.0) / 0.35 for a in ARTS]
    return v


def plan_all(jobs):
    chunks = [jobs[i:i + 200] for i in range(0, len(jobs), 200)]

    def one(ch):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            for j in ch:
                f.write(json.dumps({"name": j["name"], "ipa": j["ipa"], "params": j["params"]}, ensure_ascii=False) + "\n")
            path = f.name
        out = subprocess.run([PLAN, path], capture_output=True, text=True, check=True).stdout
        return [json.loads(l) for l in out.splitlines() if l.strip()]

    with ThreadPoolExecutor(14) as ex:
        return {d["name"]: d for part in ex.map(one, chunks) for d in part}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "data/planner_data.pt"
    cols = json.load(open("data/ds/columns.json")); ix = {c: i for i, c in enumerate(cols)}
    man = [json.loads(l) for l in open("data/ds/manifest.jsonl")]
    jobs = [j for j in man if j["kind"] != "random+jitter"]
    plans = plan_all(jobs)
    frames = {}
    for f in sorted(glob.glob("data/ds/shard_*.npz")):
        z = np.load(f)
        fr_all, off = z["frames"], z["frame_off"]  # load once per shard (each z[...] access re-reads the array)
        for k, name in enumerate(z["names"]):
            frames[str(name)] = fr_all[off[k]:off[k + 1]].copy()
    vocab = sorted({s["ipa"] for p in plans.values() for s in p["segments"]} | {PAUSE})
    cmd_v = [ix[f"cmd_{c}"] for c in CONTROL_NAMES]; cmd_w = [ix[f"w_{c}"] for c in CONTROL_NAMES]
    xs = [ix[f"x_{n}"] for n in ENGINE_NAMES]
    src = [ix[f"src_{c}"] for c in ("f0", "abduction", "closure", "effort", "gate")]
    data, skipped = [], 0
    for j in jobs:
        if j["name"] not in plans or j["name"] not in frames:
            skipped += 1; continue
        segs = plans[j["name"]]["segments"]; fr = frames[j["name"]]
        toks, kinds, stress, flags, durs = [], [], [], [], []
        prev_end = segs[0]["t0"]
        for i, s in enumerate(segs):
            if s["t0"] > prev_end + 1e-6:  # a gap between utterances: a pause segment
                toks.append(PAUSE); kinds.append(KINDS.index("pause")); stress.append(0); flags.append([0, 1, j["lang"] == "en"]); durs.append(s["t0"] - prev_end)
            word_final = i + 1 == len(segs) or segs[i + 1].get("word") != s.get("word")
            toks.append(s["ipa"]); kinds.append(KINDS.index(s["kind"]) if s["kind"] in KINDS else KINDS.index("?"))
            stress.append(0 if s["stress"] is None else int(s["stress"]) + 1)
            flags.append([float(s.get("nasal", False)), float(word_final), float(j["lang"] == "en")])
            durs.append(s["t1"] - s["t0"]); prev_end = s["t1"]
        data.append(dict(name=j["name"], split=j["split"], lang=j["lang"], kind=j["kind"], text=j["text"], ipa=j["ipa"],
                         tok=toks, kinds=kinds, stress=stress, flags=flags, durs=durs, t_start=segs[0]["t0"],
                         params=param_vector(j["params"]), base_f0=j["params"].get("f0", 110.0),
                         t=fr[:, ix["t"]].copy(), cmd_v=fr[:, cmd_v].copy(), cmd_w=fr[:, cmd_w].copy(), x=fr[:, xs].copy(), src=fr[:, src].copy()))
    torch.save(dict(vocab=vocab, data=data), out)
    from collections import Counter
    print(f"{len(data)} utterances ({skipped} skipped), vocabulary {len(vocab)} symbols, splits {dict(Counter(d['split'] for d in data))}, kinds {dict(Counter(d['kind'] for d in data))} -> {out}")
    # timing consistency: the last segment's end vs the dumped clock
    errs = [abs((d["t_start"] + sum(d["durs"])) - plans[d["name"]]["end"] + 0.35) for d in data[:200]]
    print(f"timeline check: |start + sum(durations) - (plan end - 0.35)| max {max(errs) * 1000:.2f} ms over 200 utterances")


if __name__ == "__main__":
    main()
