"""Download the multi-speaker sets for the voice latent space (both CC BY 4.0).

usage: python scripts/download_multispeaker.py [mls|libritts|all|index]
  mls       MLS French dev + test (facebook/multilingual_librispeech on the HF hub): 36 speakers (18 F, 18 M), ~1.2 GB
            -> data/corpora/mls_fr_raw/data/mls_french/{dev,test}/ (tarballs) and data/corpora/mls_fr_all/<spk>/*.flac
  libritts  LibriTTS-R dev-clean + test-clean (openslr.org/141): ~79 speakers, ~2.6 GB
            -> data/corpora/libritts_r_full/LibriTTS_R/{dev-clean,test-clean}/<spk>/<chapter>/*.wav
Writes data/corpora/speakers_multi.json: speaker -> {corpus, lang, gender, split, n_files}. Archives are extracted with
tarfile's "data" filter (no absolute paths, links or devices).
"""
import glob
import json
import os
import subprocess
import sys
import tarfile

ROOT = "data/corpora"


def extract(tgz, dest):
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(tgz) as t:
        t.extractall(dest, filter="data")


def mls():
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    files = [f for f in api.list_repo_files("facebook/multilingual_librispeech", repo_type="dataset")
             if f.startswith("data/mls_french/") and ("/dev/" in f or "/test/" in f)]
    for i, f in enumerate(files):
        p = os.path.join(f"{ROOT}/mls_fr_raw", f)
        if not os.path.exists(p):
            hf_hub_download("facebook/multilingual_librispeech", f, repo_type="dataset", local_dir=f"{ROOT}/mls_fr_raw")
        if f.endswith(".tar.gz"):
            extract(p, f"{ROOT}/mls_fr_all_tmp")
        if i % 10 == 0:
            print(f"  mls {i + 1}/{len(files)}", flush=True)
    # flatten to mls_fr_all/<speaker>/<file>.flac (whatever the archive layout)
    n = 0
    for fl in glob.glob(f"{ROOT}/mls_fr_all_tmp/**/*.flac", recursive=True) + glob.glob(f"{ROOT}/mls_fr_all_tmp/**/*.opus", recursive=True):
        spk = os.path.basename(fl).split("_")[0]
        d = f"{ROOT}/mls_fr_all/{spk}"; os.makedirs(d, exist_ok=True)
        os.replace(fl, f"{d}/{os.path.basename(fl)}"); n += 1
    subprocess.run(["rm", "-rf", f"{ROOT}/mls_fr_all_tmp"], check=True)
    print(f"  mls: {n} files", flush=True)


def libritts():
    os.makedirs(f"{ROOT}/libritts_r_full", exist_ok=True)
    for part in ("dev_clean", "test_clean"):
        tgz = f"{ROOT}/libritts_r_full/{part}.tar.gz"
        if not os.path.exists(tgz):
            subprocess.run(["curl", "-sSfL", "-o", tgz + ".part", f"https://www.openslr.org/resources/141/{part}.tar.gz"], check=True)
            os.replace(tgz + ".part", tgz)
        extract(tgz, f"{ROOT}/libritts_r_full")
        print(f"  libritts {part} extracted", flush=True)
    sp = f"{ROOT}/libritts_r_full/SPEAKERS.TXT"
    if not os.path.exists(sp):
        # the LibriSpeech speaker list (gender) is not always served; gender is only used for reporting
        if subprocess.run(["curl", "-sSfL", "-o", sp, "https://www.openslr.org/resources/12/SPEAKERS.TXT"]).returncode != 0 and os.path.exists(sp):
            os.remove(sp)


def index():
    spk = {}
    meta = f"{ROOT}/mls_fr_raw/data/mls_french/metainfo.txt"
    gender = {}
    for line in open(meta).readlines()[1:]:
        c = [x.strip() for x in line.split("|")]
        if len(c) > 2:
            gender[c[0]] = (c[1], c[2])
    for d in sorted(glob.glob(f"{ROOT}/mls_fr_all/*")):
        s = os.path.basename(d)
        g, part = gender.get(s, ("?", "?"))
        spk[f"mls_{s}"] = dict(corpus="mls_fr", lang="fr", gender=g, split=part, n_files=len(os.listdir(d)), dir=d)
    lg = {}
    sp = f"{ROOT}/libritts_r_full/SPEAKERS.TXT"
    if os.path.exists(sp):
        for line in open(sp):
            if line.startswith(";"):
                continue
            c = [x.strip() for x in line.split("|")]
            if len(c) > 1:
                lg[c[0]] = c[1]
    for part in ("dev-clean", "test-clean"):
        for d in sorted(glob.glob(f"{ROOT}/libritts_r_full/LibriTTS_R/{part}/*")):
            s = os.path.basename(d)
            spk[f"ltts_{s}"] = dict(corpus="libritts_r", lang="en", gender=lg.get(s, "?"), split=part,
                                    n_files=len(glob.glob(f"{d}/*/*.wav")), dir=d)
    json.dump(spk, open(f"{ROOT}/speakers_multi.json", "w"), indent=1)
    from collections import Counter
    print(f"{len(spk)} speakers:", dict(Counter((v["lang"], v["gender"]) for v in spk.values())), f"-> {ROOT}/speakers_multi.json")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("mls", "all"):
        mls()
    if which in ("libritts", "all"):
        libritts()
    index()


if __name__ == "__main__":
    main()
