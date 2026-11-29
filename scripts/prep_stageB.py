"""Stage B data: real French speech (MLS male subset) cut into 8-word crops, with the engine's segments for each crop and the
real word timings (forced alignment, data/durations_mls_fr.json), for end-to-end planner training through the renderer.

usage: python scripts/prep_stageB.py [out.pt]
Each crop: the per-word IPA (espeak), the rule-based planner's segments (defaults) with their word index, pause segments
where the speaker paused (> 60 ms between words), the real duration of every word and pause, and where the crop starts in
the recording. Held-out test utterances (the WER sentences) are excluded; 5% of the rest (by utterance) are validation.
"""
import hashlib
import json
import subprocess
import sys
import tempfile

import torch

from diff_chimera.planner import KINDS

PLAN = "./exporter/target/release/plan_segments"
PAUSE = "‖"
T_START = 0.11  # where the planner's first segment starts on the voice clock


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "data/stageB_fr.pt"
    rows = [r for r in json.load(open("data/durations_mls_fr.json")) if not r["test"]]
    crops = []
    for r in rows:
        w = r["words"]
        for s0 in range(0, max(1, len(w) - 7), 6):
            ws = w[s0:s0 + 8]
            if len(ws) < 6:
                continue
            crops.append(dict(utt=r["id"], words=ws))
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for i, c in enumerate(crops):
            f.write(json.dumps({"name": f"c{i}", "ipa": " ".join(x["ipa"] for x in c["words"]), "params": {}}, ensure_ascii=False) + "\n")
        path = f.name
    plans = {json.loads(l)["name"]: json.loads(l) for l in subprocess.run([PLAN, path], capture_output=True, text=True, check=True).stdout.splitlines()}
    data, skipped = [], 0
    for i, c in enumerate(crops):
        segs = plans[f"c{i}"]["segments"]
        ws = c["words"]
        if any(s.get("word") is None for s in segs) or max(s["word"] for s in segs) != len(ws) - 1:
            skipped += 1; continue  # the planner merged/split words: no reliable word mapping
        tok, kinds, stress, flags, durs, word_of = [], [], [], [], [], []
        for k, wd in enumerate(ws):
            if k > 0 and wd["start"] - ws[k - 1]["end"] > 0.06:  # the speaker paused
                tok.append(PAUSE); kinds.append(KINDS.index("pause")); stress.append(0); flags.append([0.0, 1.0, 0.0])
                durs.append(wd["start"] - ws[k - 1]["end"]); word_of.append(-1)
            mine = [s for s in segs if s["word"] == k]
            for j, s in enumerate(mine):
                tok.append(s["ipa"]); kinds.append(KINDS.index(s["kind"]) if s["kind"] in KINDS else KINDS.index("?"))
                stress.append(0 if s["stress"] is None else int(s["stress"]) + 1)
                flags.append([float(s.get("nasal", False)), float(j == len(mine) - 1), 0.0])
                durs.append(s["t1"] - s["t0"]); word_of.append(k)
        word_real = [wd["end"] - wd["start"] for wd in ws]
        h = int(hashlib.md5(c["utt"].encode()).hexdigest(), 16) % 100
        data.append(dict(utt=c["utt"], split="val" if h < 5 else "train", text=" ".join(wd["word"] for wd in ws),
                         tok=tok, kinds=kinds, stress=stress, flags=flags, durs=durs, word_of=word_of, word_real=word_real,
                         audio_start=ws[0]["start"] - T_START, audio_end=ws[-1]["end"] + 0.2, t_start=T_START,
                         params=[0.0] * 26, base_f0=110.0))
    torch.save(data, out)
    n_tr = sum(d["split"] == "train" for d in data)
    print(f"{len(data)} crops from {len(rows)} utterances ({skipped} skipped: word mapping), train {n_tr} / val {len(data) - n_tr} -> {out}")
    print("example:", data[0]["text"], "| segments", len(data[0]["tok"]), "| real duration", round(data[0]["audio_end"] - data[0]["audio_start"], 2), "s")


if __name__ == "__main__":
    main()
