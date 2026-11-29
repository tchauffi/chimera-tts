"""More, and more natural, voices: MLS French train (one archive per speaker), LibriTTS-R train-clean-100, a subset of EARS.

usage: python scripts/download_more_voices.py [mls|libritts|ears|index|all] [n_ears]   (default all, 24 EARS speakers)
  mls       facebook/multilingual_librispeech, data/mls_french/train: the smallest archive of each of the 142 speakers
            (CC BY 4.0) -> data/corpora/mls_fr_train/<spk>/*.flac, transcripts and metainfo (gender)
  libritts  openslr.org/141 train_clean_100 (247 speakers, CC BY 4.0) -> data/corpora/libritts_r_full/LibriTTS_R/train-clean-100
  ears      github.com/facebookresearch/ears_dataset releases (CC BY-NC 4.0: research use): 107 speakers in read,
            conversational, emotional and whispered styles; the first n speakers -> data/corpora/ears/<pXXX>/*.wav,
            transcripts.json and speaker_statistics.json from the repository
  index     data/corpora/speakers_more.json: speaker -> {corpus, lang, gender, dir, n_files}
Archives are extracted with tarfile's "data" filter; zip members are checked to stay inside the target directory.
"""
import glob
import json
import os
import subprocess
import sys
import tarfile
import zipfile

ROOT = "data/corpora"


def fetch(url, dst):
    if not os.path.exists(dst):
        subprocess.run(["curl", "-sSfL", "-o", dst + ".part", url], check=True)
        os.replace(dst + ".part", dst)


def unzip(path, dest):
    os.makedirs(dest, exist_ok=True)
    base = os.path.realpath(dest)
    with zipfile.ZipFile(path) as z:
        for m in z.infolist():
            target = os.path.realpath(os.path.join(dest, m.filename))
            if not target.startswith(base + os.sep):
                raise ValueError(f"unsafe path in {path}: {m.filename}")
        z.extractall(dest)


def mls():
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    files = api.list_repo_files("facebook/multilingual_librispeech", repo_type="dataset")
    tars = [f for f in files if f.startswith("data/mls_french/train/") and f.endswith(".tar.gz")]
    info = api.get_paths_info("facebook/multilingual_librispeech", tars, repo_type="dataset")
    best = {}
    for i in info:
        s = i.path.split("/")[-1].split("_")[0]
        if s not in best or (i.size or 0) < best[s][1]:
            best[s] = (i.path, i.size or 0)
    for f in ["data/mls_french/train/transcripts.txt", "data/mls_french/metainfo.txt"]:
        if f in files:
            hf_hub_download("facebook/multilingual_librispeech", f, repo_type="dataset", local_dir=f"{ROOT}/mls_fr_raw")
    for n, (path, _) in enumerate(sorted(best.values())):
        p = hf_hub_download("facebook/multilingual_librispeech", path, repo_type="dataset", local_dir=f"{ROOT}/mls_fr_raw")
        tmp = f"{ROOT}/mls_fr_train_tmp"
        with tarfile.open(p) as t:
            t.extractall(tmp, filter="data")
        for fl in glob.glob(f"{tmp}/**/*.flac", recursive=True) + glob.glob(f"{tmp}/**/*.opus", recursive=True):
            spk = os.path.basename(fl).split("_")[0]
            os.makedirs(f"{ROOT}/mls_fr_train/{spk}", exist_ok=True)
            os.replace(fl, f"{ROOT}/mls_fr_train/{spk}/{os.path.basename(fl)}")
        subprocess.run(["rm", "-rf", tmp], check=True)
        if n % 20 == 0:
            print(f"  mls {n + 1}/{len(best)}", flush=True)


def libritts():
    d = f"{ROOT}/libritts_r_full"; os.makedirs(d, exist_ok=True)
    tgz = f"{d}/train_clean_100.tar.gz"
    fetch("https://www.openslr.org/resources/141/train_clean_100.tar.gz", tgz)
    with tarfile.open(tgz) as t:
        t.extractall(d, filter="data")
    print("  libritts train-clean-100 extracted", flush=True)


def ears(n):
    d = f"{ROOT}/ears"; os.makedirs(d, exist_ok=True)
    for f in ("transcripts.json", "speaker_statistics.json"):
        fetch(f"https://raw.githubusercontent.com/facebookresearch/ears_dataset/main/{f}", f"{d}/{f}")
    for i in range(1, n + 1):
        s = f"p{i:03d}"
        if os.path.isdir(f"{d}/{s}"):
            continue
        z = f"{d}/{s}.zip"
        fetch(f"https://github.com/facebookresearch/ears_dataset/releases/download/dataset/{s}.zip", z)
        unzip(z, d); os.remove(z)
        print(f"  ears {s}", flush=True)


def index():
    spk = {}
    gender = {}
    for line in open(f"{ROOT}/mls_fr_raw/data/mls_french/metainfo.txt").readlines()[1:]:
        c = [x.strip() for x in line.split("|")]
        if len(c) > 2:
            gender[c[0]] = c[1]
    for d in sorted(glob.glob(f"{ROOT}/mls_fr_train/*")):
        s = os.path.basename(d)
        spk[f"mlst_{s}"] = dict(corpus="mls_fr_train", lang="fr", gender=gender.get(s, "?"), dir=d, n_files=len(os.listdir(d)))
    lt = f"{ROOT}/libritts_r_full/LibriTTS_R/train-clean-100"
    lgender = {}
    if os.path.exists(f"{lt}/SPEAKERS.txt"):
        for line in open(f"{lt}/SPEAKERS.txt"):
            c = [x.strip() for x in line.split("|")]
            if not line.startswith(";") and len(c) > 1:
                lgender[c[0]] = c[1]
    for d in sorted(glob.glob(f"{lt}/*")):
        s = os.path.basename(d)
        if os.path.isdir(d) and s.isdigit():
            spk[f"lttr_{s}"] = dict(corpus="libritts_r_train", lang="en", gender=lgender.get(s, "?"), dir=d, n_files=len(glob.glob(f"{d}/*/*.wav")))
    stats = json.load(open(f"{ROOT}/ears/speaker_statistics.json")) if os.path.exists(f"{ROOT}/ears/speaker_statistics.json") else {}
    for d in sorted(glob.glob(f"{ROOT}/ears/p*")):
        if not os.path.isdir(d):
            continue
        s = os.path.basename(d)
        g = str(stats.get(s, {}).get("gender", "?"))[:1].upper()
        spk[f"ears_{s}"] = dict(corpus="ears", lang="en", gender=g if g in ("F", "M") else "?", dir=d, n_files=len(glob.glob(f"{d}/*.wav")))
    json.dump(spk, open(f"{ROOT}/speakers_more.json", "w"), indent=1)
    from collections import Counter
    print(f"{len(spk)} speakers:", dict(Counter((v['corpus'], v['gender']) for v in spk.values())), f"-> {ROOT}/speakers_more.json")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    n_ears = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    if which in ("mls", "all"):
        mls()
    if which in ("ears", "all"):
        ears(n_ears)
    if which in ("libritts", "all"):
        libritts()
    index()


if __name__ == "__main__":
    main()
