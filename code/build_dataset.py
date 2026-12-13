"""Build the cleaned exam MCQ dataset (data/questions.jsonl) and the calibration/test split (data/split.json).

Sources (downloaded to raw/):
  JEE Advanced  daman1209arora/jeebench (HF, MIT)          single-correct "MCQ" type only
  JEE Main      ruh-ai/gemini13kjee (HF)                   2019-2024 online papers, "mcq" type, stratified sample
  UPSC GS-I     BhavishyaIAS/Bhavishya.PSC (GitHub)        General Studies Paper I, 2017-2026

Usage:  python -I code/build_dataset.py raw data
"""
import gzip, html, json, re, sys, random, collections
import pandas as pd

SEED = 42
RAW, OUT = sys.argv[1], sys.argv[2]

# marking scheme for the single-correct MCQ part of each exam: (+a, -b)
MARKS = {"JEE Advanced": (3.0, 1.0), "JEE Main": (4.0, 1.0), "UPSC GS-I": (2.0, 2.0 / 3.0)}
FIGURE_WORDS = re.compile(r"\b(figure|diagram|shown below|shown above|graph shown|given graph|adjoining|in the fig)\b", re.I)
JEE_MAIN_N = 600            # questions sampled from JEE Main (200 per subject)
UPSC_YEARS = range(2017, 2027)
FRESH_YEARS = {2025, 2026}  # most recent papers, reported separately (contamination check)


def clean_html(s):
    s = s or ""
    s = re.sub(r"<br\s*/?>|</p>\s*<p>", "\n", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s).replace("$$", "$")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n", s)
    return s.strip()


def ok(item):
    """Cleaning rules: 4 non-empty distinct options, one key, no figure reference."""
    o = item["options"]
    if len(o) != 4 or any(not x.strip() for x in o) or len({x.strip().lower() for x in o}) < 4:
        return False
    if item["answer"] not in range(4):
        return False
    if FIGURE_WORDS.search(item["question"]) or "<img" in item["question"] or any("<img" in x for x in o):
        return False
    return len(item["question"]) >= 15


def jee_advanced():
    df = pd.read_parquet(f"{RAW}/jeebench.parquet")
    df = df[df.type == "MCQ"]
    subj = {"phy": "Physics", "chem": "Chemistry", "math": "Mathematics"}
    out = []
    for r in df.itertuples():
        q = r.question
        # options are written inline as (A) ... (B) ... (C) ... (D) ...
        m = re.search(r"\(A\)(.*?)\(B\)(.*?)\(C\)(.*?)\(D\)(.*)$", q, re.S)
        if not m:
            continue
        stem = q[:m.start()].strip()
        opts = [re.sub(r"\s+", " ", x).strip() for x in m.groups()]
        year = int(re.search(r"(\d{4})", r.description).group(1))
        pid = re.sub(r"\W+", "", r.description.replace("JEE Adv", "")).lower()
        out.append(dict(id=f"jeeadv-{pid}-{r.index}", exam="JEE Advanced", year=year, paper=r.description,
                        subject=subj[r.subject], question=re.sub(r"\n\s*\n+", "\n", stem), options=opts,
                        answer="ABCD".index(r.gold.strip())))
    return out


def jee_main():
    df = pd.read_parquet(f"{RAW}/jeemain.parquet")
    df = df[(df.question_type == "mcq") & df.paper_id.str.startswith("jee-main-")]
    df = df.assign(year=df.paper_id.str.extract(r"(\d{4})")[0].astype(int))
    df = df[df.year >= 2019]
    subj = {"physics": "Physics", "chemistry": "Chemistry", "maths": "Mathematics"}
    pool = collections.defaultdict(list)
    for r in df.itertuples():
        opts = json.loads(r.options)
        key = json.loads(r.correct_option) if r.correct_option else []
        if len(opts) != 4 or len(key) != 1 or any("<img" in (o.get("content") or "") for o in opts) or "<img" in r.question:
            continue
        ids = [o["identifier"] for o in opts]
        if ids != ["A", "B", "C", "D"]:
            continue
        item = dict(id=f"jeemain-{r.question_id}", exam="JEE Main", year=int(r.year), paper=r.paper_id,
                    subject=subj[r.subject], question=clean_html(r.question),
                    options=[clean_html(o["content"]) for o in opts], answer=ids.index(key[0]))
        if ok(item):
            pool[item["subject"]].append(item)
    rng = random.Random(SEED)
    out = []
    for s in sorted(pool):
        items = sorted(pool[s], key=lambda x: x["id"])
        out += rng.sample(items, min(JEE_MAIN_N // 3, len(items)))
    return out


def upsc():
    d = json.load(gzip.open(f"{RAW}/upsc_bhavishya.json.gz", "rt", encoding="utf-8"))
    track = d["tracks"]["upsc/civil-services"]
    theme = {m["code"]: (m.get("subject_own") or {}).get("title") or m["code"] for m in track["micro_themes"]}
    out = []
    for q in track["questions"]:
        if q["year"] not in UPSC_YEARS or q["paper_label"] != "General Studies Paper I":
            continue
        key = (q.get("correct_option") or "").strip().upper()
        if key not in ("A", "B", "C", "D"):
            continue
        out.append(dict(id=f"upsc-{q['year']}-{q['question_no']}", exam="UPSC GS-I", year=q["year"],
                        paper=f"UPSC Prelims {q['year']} GS-I", subject=theme.get(q["micro_theme"], q["micro_theme"]),
                        question=q["text"].strip(), options=[q[f"option_{c}"].strip() for c in "abcd"],
                        answer="ABCD".index(key)))
    return out


def main():
    import os
    os.makedirs(OUT, exist_ok=True)
    raw_counts, items = {}, []
    for name, fn in [("JEE Advanced", jee_advanced), ("JEE Main", jee_main), ("UPSC GS-I", upsc)]:
        got = fn()
        kept = [x for x in got if ok(x)]
        raw_counts[name] = (len(got), len(kept))
        for x in kept:
            x["marks_right"], x["marks_wrong"] = MARKS[name]
            x["language"] = "en"
            x["fresh"] = x["year"] in FRESH_YEARS
        items += kept
    # make ids unique (a few source papers repeat a question number)
    cnt = collections.Counter()
    for x in items:
        cnt[x["id"]] += 1
        if cnt[x["id"]] > 1:
            x["id"] += f"-{cnt[x['id']]}"
    # de-duplicate on question text
    seen, uniq = set(), []
    for x in items:
        k = re.sub(r"\W+", "", x["question"].lower())[:200]
        if k not in seen:
            seen.add(k); uniq.append(x)
    with open(f"{OUT}/questions.jsonl", "w", encoding="utf-8") as f:
        for x in uniq:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    # 50/50 calibration/test split, stratified by exam, fixed seed
    rng = random.Random(SEED)
    split = {}
    for ex in MARKS:
        ids = sorted(x["id"] for x in uniq if x["exam"] == ex)
        rng.shuffle(ids)
        h = len(ids) // 2
        split.update({i: "calib" for i in ids[:h]}); split.update({i: "test" for i in ids[h:]})
    json.dump(split, open(f"{OUT}/split.json", "w"), indent=0)
    stats = {"seed": SEED, "per_source_found_kept": raw_counts, "after_dedup": len(uniq),
             "per_exam": dict(collections.Counter(x["exam"] for x in uniq)),
             "per_exam_subject": {f"{a}|{b}": c for (a, b), c in collections.Counter((x["exam"], x["subject"]) for x in uniq).items()},
             "answer_letter_dist": {ex: dict(collections.Counter("ABCD"[x["answer"]] for x in uniq if x["exam"] == ex)) for ex in MARKS},
             "fresh": sum(x["fresh"] for x in uniq),
             "split": dict(collections.Counter(split.values()))}
    json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
