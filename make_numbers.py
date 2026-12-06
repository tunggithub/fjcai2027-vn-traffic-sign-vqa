"""Every number the paper prints, as LaTeX macros (plan
`docs/superpowers/plans/2026-11-30-bai-bao-fjcai.md`, Task 2).

The text never types a result: it writes `\\recHeldTunedAtOne`, and this script decides
what that is. Recognition numbers are read from the committed reports in `outputs/`
(re-embedding every crop takes a quarter of an hour and would only reproduce them); the
bench numbers are computed here from the verdict files, with the same bootstrap and the
same seeds as `results_table.py` and `paired_report.py`, on the 386 questions of the 32
library classes.

Names: a group prefix (rec, detRec, lib, split, vqa, diff, judge, data), then the
configuration (Blind, Vlm, Nine, Frozen, Tuned, Bk, Oracle), the subset (Known, Held, Know, See), the
measure (AtOne, AtFive, Lo, Hi, N). Letters only, because TeX macro names are.

  uv run python paper-fjcai/make_numbers.py      # writes paper-fjcai/numbers.tex
"""
from __future__ import annotations
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "numbers.tex"
REPORTS = ROOT / "outputs"

# Paper name -> verdict file (outputs/<name>.jsonl). Every configuration is graded by
# Claude Opus 5.5 (re-judged 2026-12-05, answer keys from the current bench). The 2B VLM is
# the rerun on the same server as the pipelines (TIEN-DO, phase 4). Bk is the 2B VLM given the
# whole knowledge base and Oracle the pipeline on annotated boxes and labels (advisor review
# of paper v1, P0-1).
VERDICTS = {"Blind": "judged_opus_blind_2b", "Vlm": "judged_opus_s0_2b_v3",
            "Nine": "judged_opus_l0_9b_bf16", "Frozen": "judged_opus_s1", "Tuned": "judged_opus_ft",
            "Bk": "judged_opus_bk", "Oracle": "judged_opus_o"}
# The 9B as first run: OpenRouter routed each request to the fastest provider, some in fp8
# or fp4. The paper's 9B is the re-run pinned to one bf16 provider (P0-4); this is the check.
NINE_MIXED = "judged_opus_l0_9b"
# Paper name -> prediction file (predictions/<name>.jsonl), for reading the answers themselves.
PREDICTIONS = {"Blind": "bench_blind_2b", "Vlm": "B0_s0_2b_v3", "Nine": "B0_l0_9b_bf16",
               "Frozen": "S1_2b", "Tuned": "FT_2b", "Bk": "BK_2b", "Oracle": "O_2b"}
# Paired differences the paper reports: perception against each baseline, the knowledge-matched
# baseline against the 2B VLM (what the knowledge base alone buys), and the oracle's headroom.
DIFFS = (("Tuned", "Frozen"), ("Tuned", "Vlm"), ("Tuned", "Nine"), ("Frozen", "Vlm"),
         ("Frozen", "Nine"), ("Tuned", "Bk"), ("Frozen", "Bk"), ("Bk", "Vlm"), ("Bk", "Nine"),
         ("Oracle", "Tuned"))
_NUM = re.compile(r"[+\-−]?\d+\.\d+")


def f3(x: float) -> str:
    return f"{x:.3f}"


def s3(x: float) -> str:
    return f"{x:+.3f}"


def _floats(cell: str) -> list:
    return [float(m.replace("−", "-")) for m in _NUM.findall(cell)]


def table(text: str, *headings: str) -> dict:
    """{first cell: [cells]} of the first table after the given headings, in order."""
    pos = 0
    for h in headings:
        pos = text.index(h, pos)
    rows, started = {}, False
    for line in text[pos:].splitlines()[1:]:
        if line.startswith("|"):
            started = True
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not set(cells[0]) <= set("-: "):
                rows[cells[0]] = cells
        elif started:
            break
    return rows


def recognition() -> dict:
    text = (REPORTS / "recall_s1_ft.md").read_text(encoding="utf-8")
    out = {}
    for boxes, prefix in (("## Boxes: gt", "rec"), ("## Boxes: detector", "detRec")):
        t = table(text, boxes)
        for basket, name in (("known", "Known"), ("held_out_kept", "Held")):
            c = t[basket]
            d = _floats(c[4])
            p = prefix + name
            out |= {p + "N": c[1], p + "FrozenAtOne": f3(_floats(c[2])[0]),
                    p + "TunedAtOne": f3(_floats(c[3])[0]),
                    p + "Diff": s3(d[0]), p + "DiffLo": s3(d[1]), p + "DiffHi": s3(d[2]),
                    p + "FrozenAtFive": f3(_floats(c[5])[0]), p + "TunedAtFive": f3(_floats(c[6])[0])}
    return out


def library() -> dict:
    text = (REPORTS / "recall_library_scale.md").read_text(encoding="utf-8")
    out = {}
    levels = {"84 = 32 + family": "Mid", "120 = 84 + random": "Large"}
    for basket, name in (("### known", "Known"), ("### held_out_kept", "Held")):
        t = table(text, "## Boxes: gt", basket)
        for row, c in t.items():
            for enc, (r1, diff, r5) in (("Frozen", (1, 2, 3)), ("Tuned", (4, 5, 6))):
                p = f"lib{name}{enc}"
                if row in levels:
                    lv = levels[row]
                    d = _floats(c[diff])
                    out |= {p + lv: f3(_floats(c[r1])[0]), p + lv + "AtFive": f3(_floats(c[r5])[0]),
                            p + lv + "Diff": s3(d[0]), p + lv + "DiffLo": s3(d[1]),
                            p + lv + "DiffHi": s3(d[2])}
                elif row.startswith("control"):
                    out |= {p + "Ctrl": f3(_floats(c[r1])[0]), p + "CtrlAtFive": f3(_floats(c[r5])[0])}
    return out


def splits() -> dict:
    text = (REPORTS / "recall_resplit.md").read_text(encoding="utf-8")
    t = table(text, "## Boxes: gt")
    out = {}
    named = {"S1 held-out recall@1, 32": "splitFrozen", "FT held-out recall@1, 32": "splitTuned",
             "FT − S1 held-out recall@1, 32": "splitGain", "FT held-out recall@5, 32": "splitTunedAtFive",
             "S1 held-out recall@1, 120": "splitFrozenLarge", "FT held-out recall@1, 120": "splitTunedLarge",
             "FT − S1 held-out recall@1, 120": "splitGainLarge",
             "FT held-out recall@5, 120": "splitTunedLargeAtFive",
             "FT recall@1 on the trained classes, 32": "splitTunedKnown"}
    for row, p in named.items():
        c = t[row]
        mean_sd, (m, lo, hi), seed_sd = _floats(c[2]), _floats(c[3]), _floats(c[4])[0]
        gain = "Gain" in p
        fmt = s3 if gain else f3
        # a gain is read as a difference ("splitGain"); a recall as a mean ("splitTunedMean")
        out |= {p if gain else p + "Mean": fmt(m), p + "Sd": f3(mean_sd[1]),
                p + "Lo": fmt(lo), p + "Hi": fmt(hi), p + "SeedSd": f3(seed_sd)}
    out["splitRuns"] = t["FT held-out recall@1, 32"][1]
    per = table(text, "## Boxes: gt", "| split |")
    wins = runs = 0
    split_means = []
    for c in per.values():
        frozen = _floats(c[3])[0]
        seeds = _floats(c[4])
        wins += sum(s > frozen for s in seeds)
        runs += len(seeds)
        split_means.append(sum(seeds) / len(seeds))
    out |= {"splitWins": f"{wins}/{runs}", "splitN": str(len(per)),
            "splitTunedWorst": f3(min(split_means)), "splitTunedBest": f3(max(split_means))}
    return out


def judge() -> dict:
    """The blind human check of the judge on the outputs the paper reports (human_check.py,
    advisor review of paper v1, P0-2)."""
    text = (REPORTS / "human_check" / "report.md").read_text(encoding="utf-8")
    items = re.search(r"items: \*\*(\d+)\*\*", text).group(1)
    agree = re.search(r"agreement: \*\*\d+/\d+ = ([\d.]+)\*\*", text).group(1)
    kappa = re.search(r"Cohen kappa: \*\*([\d.]+)\*\*", text).group(1)
    per_config = re.search(r"sample: (\d+) answers per configuration", text).group(1)
    by_config = table(text, "## By configuration")
    rates = [float(c[2]) for c in by_config.values() if c[0] != "configuration"]
    dis = table(text, "## Disagreements")
    rows = [c for c in dis.values() if c[0] != "item"]
    stricter = sum(1 for c in rows if c[-2] == "1" and c[-1] == "0")
    return {"judgeN": items, "judgeAgree": f3(float(agree)), "judgeKappa": f3(float(kappa)),
            "judgePerConfig": per_config, "judgeAgreeMin": f3(min(rates)),
            "judgeAgreeMax": f3(max(rates)), "judgeDisagree": str(len(rows)),
            "judgeStricter": str(stricter)}


def vqa() -> dict:
    import bench
    import dropped
    import ks_split as ks
    import score_bench as S
    from data import load_objects

    images = load_objects()
    full = bench.load()
    rows = dropped.library_rows(full, images)
    v = {k: S.load_verdicts(REPORTS / f"{f}.jsonl") for k, f in VERDICTS.items()}
    subsets = {"": lambda r: True, "Know": lambda r: r["group"] == ks.KNOW,
               "See": lambda r: r["group"] == ks.SEE, "Held": lambda r: r["touches_held_out"],
               # the dataset's own questions against the generated ones (P0-3)
               "Orig": lambda r: r["source"] == "original", "Gen": lambda r: r["source"] != "original"}
    out = {"vqaN": str(len(rows)), "vqaFullN": str(len(full)),
           "vqaImages": str(len({r["image_id"] for r in rows})),
           "vqaFullImages": str(len({r["image_id"] for r in full})),
           "vqaOriginalN": str(sum(r["source"] == "original" for r in rows)),
           "vqaGeneratedN": str(sum(r["source"] != "original" for r in rows))}
    for sub, keep in subsets.items():
        part = [r for r in rows if keep(r)]
        if sub:
            out[f"vqa{sub}N"] = str(len(part))
        for name, verdicts in v.items():
            acc = S.metrics(part, verdicts)["overall"]
            lo, hi = S.bootstrap_ci(part, verdicts)
            out |= {f"vqa{name}{sub}": f3(acc), f"vqa{name}{sub}Lo": f3(lo), f"vqa{name}{sub}Hi": f3(hi)}
        for left, right in DIFFS:
            d, lo, hi = S.paired_diff_ci(part, v[left], v[right])
            p = f"diff{left}{right}{sub}"
            # a table cell prints its mark: a dagger when the interval includes zero
            mark = "" if lo > 0 or hi < 0 else r"$^\dagger$"
            out |= {p: s3(d), p + "Lo": s3(lo), p + "Hi": s3(hi), p + "Mark": mark}
    types = sorted({r["question_type"] for r in rows})
    for qt in types:
        camel = "".join(w.capitalize() for w in qt.split("_"))
        part = [r for r in rows if r["question_type"] == qt]
        out[f"vqaType{camel}N"] = str(len(part))
        out[f"vqaType{camel}KnowN"] = str(sum(r["group"] == ks.KNOW for r in part))
        for name, verdicts in v.items():
            out[f"vqa{name}Type{camel}"] = f3(S.metrics(part, verdicts)["overall"])
    presence = [r for r in rows if r["question_type"] == "presence"]
    out |= {"vqaPresenceYes": str(sum(r["answers"][0].strip().lower() == "có" for r in presence)),
            "vqaPresenceNo": str(sum(r["answers"][0].strip().lower() == "không" for r in presence))}
    import json
    from aspect_check import off_aspect
    for name, f in PREDICTIONS.items():
        with open(ROOT / "predictions" / f"{f}.jsonl", encoding="utf-8") as fh:
            ans = {r["question_id"]: r["answer"] for r in map(json.loads, fh)}
        for qt, label in (("shape", "Shape"), ("count", "Count")):
            part = [r for r in rows if r["question_type"] == qt]
            out[f"vqa{name}Off{label}"] = str(sum(bool(off_aspect(qt, ans[r["question_id"]])) for r in part))
    # the 9B re-run kept its raw replies: how many came back, and how many carried the tag
    raw = {}
    with open(ROOT / "predictions" / "B0_l0_9b_bf16.raw.jsonl", encoding="utf-8") as fh:
        for r in map(json.loads, fh):
            if (r["raw"] or "").strip():
                raw[r["question_id"]] = r
    with open(ROOT / "predictions" / f"{PREDICTIONS['Nine']}.jsonl", encoding="utf-8") as fh:
        nine = [json.loads(l) for l in fh]
    out |= {"vqaNineReplied": str(len(raw)), "vqaNineTagged": str(sum(r["tagged"] for r in raw.values())),
            "vqaNineEmpty": str(sum(not r["answer"].strip() for r in nine))}
    mixed = S.load_verdicts(REPORTS / f"{NINE_MIXED}.jsonl")
    out["vqaNineMixed"] = f3(S.metrics(rows, mixed)["overall"])
    for name, verdicts in v.items():      # the full 604-question bench, as a check
        out[f"vqa{name}Full"] = f3(S.metrics(full, verdicts)["overall"])
    return out


def audit() -> dict:
    """The three flaws of the source VQA set, from audit_source.py (P0-3)."""
    text = (REPORTS / "audit_source.md").read_text(encoding="utf-8")
    images, questions = re.search(r"(\d+) images, (\d+) questions", text).groups()
    const = re.search(r"\*\*(\d+)\*\* questions = \*\*([\d.]+)\*\* of all", text)
    blind = re.search(r"question-only baseline[^*]*\*\*([\d.]+)\*\*", text).group(1)
    pairs = re.search(r"\*\*(\d+)\*\* pairs, \*\*(\d+)\*\* straddle the split = \*\*([\d.]+)\*\*", text)
    return {"auditImages": f"{int(images):,}", "auditQuestions": f"{int(questions):,}",
            "auditConst": f3(float(const.group(2))), "auditBlind": f3(float(blind)),
            "auditPairs": f"{int(pairs.group(1)):,}", "auditCross": f3(float(pairs.group(3)))}


def data() -> dict:
    import dropped
    import holdout
    from data import load_objects
    images = load_objects()
    classes = {o.class_id for im in images.values() for o in im.objects}
    held = [c for c in holdout.HELD_OUT if not dropped.is_dropped(c)]
    split = lambda s: str(sum(1 for im in images.values() if im.split == s))
    return {"dataImages": str(len(images)), "dataClasses": str(len(classes)),
            "dataTrainImages": split("train"), "dataTestImages": split("test"),
            "dataLibrary": str(len(dropped.usable_classes(images))),
            "dataDropped": str(len(dropped.DROPPED)), "dataHeld": str(len(held)),
            "dataHeldAll": str(len(holdout.HELD_OUT))}


def detector(conf: str = "0.25") -> dict:
    """The operating point the pipeline uses (`SignDetector(conf=0.25)`), from eval_detector.py."""
    import csv
    with open(ROOT / "eval_out" / "detector_eval.csv", encoding="utf-8") as fh:
        row = next(r for r in csv.DictReader(fh) if float(r["conf"]) == float(conf))
    return {"detConf": conf, "detRecall": f3(float(row["recall"])),
            "detPrecision": f3(float(row["precision"]))}


def training() -> dict:
    """The final encoder's training run and its leave-class-out confirmation, from its log."""
    log = (REPORTS / "finetune" / "nb04.log").read_text(encoding="utf-8")
    crops = re.search(r"(\d+) crop Việt Nam thuộc (\d+) lớp, (\d+) crop GTSRB, (\d+) hình vẽ", log)
    known = re.search(r"\| (\d+) lớp đã biết", log)
    lco = re.search(r"Lượt 10–19: hiệu ([+\-]\d\.\d+) \(([+\-]\d\.\d+)…([+\-]\d\.\d+)\)", log)
    seconds = re.search(r"^(\d+) giây$", log, re.M).group(1)
    run = (REPORTS / "p01_logs" / "BK_2b.log").read_text(encoding="utf-8")
    bk_seconds = re.search(r"wrote predictions/BK_2b.jsonl \((\d+)s\)", run).group(1)
    return {"trainSeconds": seconds, "vqaBkSeconds": bk_seconds,
            "trainVnCrops": crops.group(1), "trainVnClasses": crops.group(2),
            "trainGtsrbCrops": crops.group(3), "trainPictograms": crops.group(4),
            "trainKnown": known.group(1), "trainLcoGain": lco.group(1),
            "trainLcoGainLo": lco.group(2), "trainLcoGainHi": lco.group(3)}


def protocol() -> dict:
    """Sizes the robustness checks were frozen with (library_scale.py, resplit.py)."""
    import library_scale as ls
    import resplit
    tiers = [r["tier"] for r in ls.read_manifest()]
    lv = ls.levels(ls.read_manifest())
    return {"libHard": str(tiers.count("hard")), "libRandom": str(tiers.count("random")),
            "libMid": str(len(lv["84"])), "libLarge": str(len(lv["120"])),
            "libCtrlDraws": str(ls.CONTROL_DRAWS), "splitMinCrops": str(resplit.MIN_CROPS)}


def example() -> dict:
    """The worked example of Fig. 2, from example_figure.py."""
    import json
    ex = json.loads((REPORTS / "example_figure.json").read_text(encoding="utf-8"))
    truth = ex["tuned"][0]["class_id"]
    right = next(r for r in ex["frozen"] if r["class_id"] == truth)
    return {"exFrozenTop": f3(ex["frozen"][0]["score"]), "exFrozenRight": f3(right["score"]),
            "exTunedRight": f3(ex["tuned"][0]["score"]), "exTunedSecond": f3(ex["tuned"][1]["score"])}


def literature() -> dict:
    """Numbers quoted from other papers, kept here so the text types none. VLSP 2025
    MLQA-TSR: the best multimodal QA accuracy, 86.30% (proceedings p. 402-409)."""
    return {"litVlspAccuracy": "0.863"}


def numbers() -> dict:
    return (literature() | example() | recognition() | library() | splits() | judge() | vqa() | audit() | data() | detector()
            | training() | protocol())


def render(nums: dict) -> str:
    lines = ["% Generated by make_numbers.py -- do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(nums.items())]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    os.chdir(ROOT)
    OUT.write_text(render(numbers()), encoding="utf-8")
    print(f"-> {OUT}")
