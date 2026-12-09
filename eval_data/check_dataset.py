#!/usr/bin/env python3
"""Sanity checks for the NVU evaluation dataset (standard library only).

Run:  python3 check_dataset.py
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "corpus"
QFILE = HERE / "questions.json"

EXPECTED_COUNTS = {
    "answerable": 9,
    "multi_document": 6,
    "follow_up": 4,
    "ambiguous": 3,
    "unanswerable": 4,
}
EXPECTED_FILES = """admissions_policy course_registration attendance_policy grading_system
academic_probation graduation_requirements exam_regulations academic_integrity
library_services it_acceptable_use scholarships_financial_aid tuition_and_fees
student_housing internship_program research_ethics student_conduct
grievance_procedure graduate_studies study_abroad health_and_counseling""".split()
KEYS = ["id", "category", "question", "history", "reference_answer",
        "key_facts", "expected_sources", "expected_behavior"]
BEHAVIOR = {"answerable": "answer", "multi_document": "answer", "follow_up": "answer",
            "ambiguous": "clarify", "unanswerable": "abstain"}
# Strong topic words that must NOT occur anywhere in the corpus
# (one list per unanswerable question id, filled by position below).
ABSENT_STEMS = {
    "q23": ["parking", "car park", "vehicle"],
    "q24": ["cafeteria", "canteen", "restaurant", "meal"],
    "q25": ["football", "soccer", "athlet", "sports", "tryout", "try out"],
    "q26": ["dress", "attire", "clothing", "uniform"],
}
STOP = set("""the a an of for to in on at and or is are was were be do does did can i my me we you
what how when where which who whom why much many about with from this that there it its if as by
university nvu student students campus""".split())

errors = []


def err(msg):
    errors.append(msg)
    print("ERROR:", msg)


def main():
    # ---- corpus ----
    texts = {}
    files = sorted(CORPUS.glob("*.txt"))
    if len(files) != 20:
        err("expected 20 corpus files, found %d" % len(files))
    names = {f.stem for f in files}
    if names != set(EXPECTED_FILES):
        err("file name mismatch: missing=%s extra=%s" % (
            sorted(set(EXPECTED_FILES) - names), sorted(names - set(EXPECTED_FILES))))
    for f in files:
        t = f.read_text(encoding="utf-8")
        texts[f.name] = t
        n = len(t.split())
        if not 220 <= n <= 400:
            err("%s has %d words (need 220-400)" % (f.name, n))
        if any(ord(c) > 127 for c in t):
            err("%s contains non-ASCII characters" % f.name)
    print("Corpus: %d files, words per file: %s" % (
        len(files), {k.replace('.txt', ''): len(v.split()) for k, v in texts.items()}))

    # ---- questions ----
    data = json.loads(QFILE.read_text(encoding="utf-8"))
    if set(data) != {"description", "corpus_note", "questions"}:
        err("top-level keys wrong: %s" % sorted(data))
    if data.get("corpus_note") != "Fictional NVU handbook written for this project":
        err("corpus_note text differs from the required one")
    qs = data["questions"]
    if len(qs) != 26:
        err("expected 26 questions, found %d" % len(qs))
    counts = {}
    order = list(EXPECTED_COUNTS)
    last_idx = -1
    for i, q in enumerate(qs, 1):
        qid = q.get("id")
        if list(q.keys()) != KEYS and set(q.keys()) != set(KEYS):
            err("%s: keys differ from schema: %s" % (qid, sorted(q.keys())))
            continue
        if qid != "q%02d" % i:
            err("question %d has id %s" % (i, qid))
        cat = q["category"]
        counts[cat] = counts.get(cat, 0) + 1
        if cat not in EXPECTED_COUNTS:
            err("%s: bad category %s" % (qid, cat))
            continue
        if order.index(cat) < last_idx:
            err("%s: category order violated" % qid)
        last_idx = max(last_idx, order.index(cat))
        if q["expected_behavior"] != BEHAVIOR[cat]:
            err("%s: behavior %s does not fit category %s" % (qid, q["expected_behavior"], cat))
        # history
        h = q["history"]
        if cat == "follow_up":
            if len(h) != 2 or [m["role"] for m in h] != ["user", "assistant"]:
                err("%s: follow_up needs history of one user/assistant exchange" % qid)
        elif h:
            err("%s: history must be empty for %s" % (qid, cat))
        # sources and facts
        srcs = q["expected_sources"]
        for s in srcs:
            if s not in texts:
                err("%s: source %s does not exist" % (qid, s))
        if q["expected_behavior"] == "answer":
            if not srcs:
                err("%s: answer question without sources" % qid)
            kf = q["key_facts"]
            if not 1 <= len(kf) <= 3:
                err("%s: need 1-3 fact groups" % qid)
            joined = " ".join(texts.get(s, "") for s in srcs).lower()
            for g in kf:
                if not g or not any(a.lower() in joined for a in g):
                    err("%s: fact group %s not found in sources" % (qid, g))
                for a in g:
                    if not 1 <= len(a.split()) <= 4:
                        err("%s: alternative %r should be 1-4 words" % (qid, a))
            # each source must be the unique provider of at least one group
            if len(srcs) > 1:
                for s in srcs:
                    others = " ".join(texts[o] for o in srcs if o != s).lower()
                    own = texts[s].lower()
                    unique = [g for g in kf
                              if any(a.lower() in own for a in g)
                              and not any(a.lower() in others for a in g)]
                    if not unique:
                        err("%s: source %s is not uniquely needed by any fact" % (qid, s))
        else:
            if q["key_facts"] or srcs:
                err("%s: key_facts/expected_sources must be empty" % qid)
        if cat == "unanswerable" and q["reference_answer"] != "The documents do not contain this information.":
            err("%s: unanswerable reference answer must be the standard sentence" % qid)
    if counts != EXPECTED_COUNTS:
        err("category counts %s != %s" % (counts, EXPECTED_COUNTS))
    print("Category counts:", counts)

    # ---- unanswerable review ----
    all_lower = {k: v.lower() for k, v in texts.items()}
    print("\n=== Unanswerable questions: keyword review ===")
    for q in qs:
        if q["category"] != "unanswerable":
            continue
        print("\n[%s] %s" % (q["id"], q["question"]))
        words = [w for w in re.findall(r"[a-z]+", q["question"].lower())
                 if w not in STOP and len(w) > 3]
        stems = ABSENT_STEMS.get(q["id"], [])
        for kw in sorted(set(words) | set(stems)):
            hits = [(f, ln.strip()) for f, t in texts.items()
                    for ln in t.splitlines() if kw in ln.lower()]
            if hits:
                print("  keyword %-10r %d line(s):" % (kw, len(hits)))
                for f, ln in hits[:4]:
                    print("      %s: %s" % (f, ln[:110]))
            else:
                print("  keyword %-10r no hits" % kw)
        for st in stems:
            for f, t in all_lower.items():
                if st in t:
                    err("%s: absent-topic stem %r found in %s" % (q["id"], st, f))

    print()
    if errors:
        print("FAILED with %d error(s)" % len(errors))
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
