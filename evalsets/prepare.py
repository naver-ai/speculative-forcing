#!/usr/bin/env python3
"""Rebuild the evaluation prompt files instead of redistributing them.

The 30 s list is Self-Forcing's rewrite of the VBench prompts, used verbatim:
  prompts/vbench/all_dimension_extended.txt   (946 lines, md5 f94e3c4018db6deb99bd2ce272940ec5)
  prompts/vbench/all_dimension.txt            (946 original VBench prompts)
from https://github.com/guandeh17/Self-Forcing.

The 5 s list is derived from it. VBench's original list contains two prompts twice
("The bund Shanghai, oil painting" and "A beautiful coastal beach in spring, waves
lapping on sand by the shore"), and the standard scorer keys a video by its *original*
prompt text, so the two clips of a duplicated prompt would collide. We keep the first
occurrence of each, which leaves 944 prompts, and repeat each five times because the
standard protocol scores five samples per prompt. The seed is the line number, so the
file must be generated exactly this way or every clip changes.

  python evalsets/prepare.py --src /path/to/Self-Forcing/prompts/vbench

Writes vb946_ext.txt, vb946_map.json, vbench5s_x5_ext.txt, vbench5s_x5_map.json next to
this script and checks each against the md5 of the files the paper used. All four must
match; the seed of a clip is its line number, so a different file is a different result.
"""
import argparse, hashlib, json, os, shutil

EXPECT = {
    "vb946_ext.txt":           "f94e3c4018db6deb99bd2ce272940ec5",
    "vb946_map.json":          "5b13f07cf2b6fb0610eb397fb0980092",
    "vbench5s_x5_ext.txt":     "85d74b4e94bd0e24c4b0345b88c219fa",
    "vbench5s_x5_map.json":    "6a7f338a401b65b970a8911092aa3cbf",
}
SRC_MD5 = "f94e3c4018db6deb99bd2ce272940ec5"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Self-Forcing prompts/vbench directory")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    ext_src = os.path.join(a.src, "all_dimension_extended.txt")
    raw_src = os.path.join(a.src, "all_dimension.txt")
    got = md5(ext_src)
    if got != SRC_MD5:
        raise SystemExit(f"{ext_src}: md5 {got} != {SRC_MD5} expected; wrong file or revision")

    ext, raw = lines(ext_src), lines(raw_src)
    assert len(ext) == len(raw) == 946, (len(ext), len(raw))

    # 30 s: the upstream file as is, plus the index -> original-prompt map the scorer needs
    shutil.copyfile(ext_src, os.path.join(a.out, "vb946_ext.txt"))
    m946 = [{"idx": i, "prompt": raw[i], "sample": 0,
             "vbench_name": f"{raw[i]}-0.mp4"} for i in range(946)]

    # 5 s: drop the second occurrence of a duplicated ORIGINAL prompt, then 5 samples each
    seen, keep = set(), []
    for i in range(946):
        if raw[i] in seen:
            continue
        seen.add(raw[i])
        keep.append(i)
    assert len(keep) == 944, len(keep)
    with open(os.path.join(a.out, "vbench5s_x5_ext.txt"), "w", encoding="utf-8") as f:
        for i in keep:
            for _ in range(5):
                f.write(ext[i] + "\n")
    m5 = [{"idx": n, "prompt": raw[i], "sample": s,
           "vbench_name": f"{raw[i]}-{s}.mp4"}
          for n, (i, s) in enumerate((i, s) for i in keep for s in range(5))]

    for name, obj in (("vb946_map.json", m946), ("vbench5s_x5_map.json", m5)):
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)

    for name, want in EXPECT.items():
        p = os.path.join(a.out, name)
        got = md5(p)
        tag = "ok" if (want is None or got == want) else f"MISMATCH (expected {want})"
        print(f"{name:24s} {got}  {tag}")


if __name__ == "__main__":
    main()
