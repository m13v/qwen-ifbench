#!/usr/bin/env python3
"""Check the release locally. Optionally recompute strict grades with a local IFBench checkout."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLATFORMS = ("mac", "a100")
RUNS = (1, 2, 3)
RUN_KEYS = tuple(itertools.product(PLATFORMS, RUNS))
COLUMNS = ["task_id", "record", *[f"{p}_run_{r}" for p, r in RUN_KEYS],
           "text_changed", "grade_flip", "first_different_token"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_ids(ids, digest, label):
    require(isinstance(ids, list) and ids and all(type(t) is int and t >= 0 for t in ids),
            f"{label}: invalid token IDs")
    require(sha(json.dumps(ids, separators=(",", ":")).encode()) == digest,
            f"{label}: token hash mismatch")


def load_grader(folder):
    """The pinned upstream imports NLTK resources; check its cache first to keep this offline."""
    require((folder / "evaluation_lib.py").is_file(), "--grader must contain evaluation_lib.py")
    sys.dont_write_bytecode = True
    import nltk
    resources = ("tokenizers/punkt", "tokenizers/punkt_tab", "corpora/stopwords",
                 "taggers/averaged_perceptron_tagger_eng")
    for resource in resources:
        try:
            nltk.data.find(resource)
        except LookupError as error:
            raise ValueError(f"missing {resource}; point NLTK_DATA to the installed resources") from error
    sys.path.insert(0, str(folder.resolve()))
    import evaluation_lib
    return evaluation_lib


def check_output(task, ref, out, settings, grader):
    label = f"task {task['task_id']} output {ref}"
    ids = out["token_ids"]
    check_ids(ids, out["token_ids_sha256"], label)
    require(sha(out["text"].encode("utf-8")) == out["text_sha256"], f"{label}: text hash mismatch")
    eos = set(settings["eos_token_ids"])
    cap = settings["max_new_tokens"]
    require(len(ids) <= cap and not eos.intersection(ids[:-1]), f"{label}: invalid termination")
    stopped = ids[-1] in eos
    require(out["stop_reason"] == ("stop" if stopped else "length") and (stopped or len(ids) == cap),
            f"{label}: stop reason mismatch")
    flags = out["instruction_passes"]
    require(isinstance(flags, list) and len(flags) == len(task["instructions"]) and
            all(type(value) is bool for value in flags) and out["strict_pass"] is all(flags),
            f"{label}: instruction grades disagree with strict pass")
    if grader is not None:
        instructions = task["instructions"]
        inp = grader.InputExample(str(task["task_id"]), [i["id"] for i in instructions],
                                  task["prompt"], [dict(i["kwargs"]) for i in instructions])
        result = grader.test_instruction_following_strict(inp, {inp.prompt: out["text"]})
        require(result.follow_instruction_list == flags and result.follow_all_instructions == out["strict_pass"],
                f"{label}: IFBench strict grading mismatch")


def check_trials(task, source_hashes):
    task_id = task["task_id"]
    outputs = task["outputs"]
    lookup = {}
    for trial in task["trials"]:
        key = (trial["platform"], trial["run"])
        require(key in RUN_KEYS and key not in lookup, f"task {task_id}: invalid or repeated run {key}")
        lookup[key] = outputs[trial["output"]]
        seconds = trial["seconds"]
        require(type(seconds) in (int, float) and seconds > 0 and math.isfinite(seconds),
                f"task {task_id} {key}: invalid duration")
        start, end = trial["started_at"], trial["finished_at"]
        if (task_id, *key) == (245, "a100", 1):
            require(start is None and end is None, "unexpected timestamps for original A100 pilot")
        else:
            start_time, end_time = (datetime.fromisoformat(t.replace("Z", "+00:00")) for t in (start, end))
            require(start_time.tzinfo and end_time.tzinfo and end_time >= start_time,
                    f"task {task_id} {key}: invalid timestamps")
        digest = trial["source_receipt_sha256"]
        require(re.fullmatch("[0-9a-f]{64}", digest) and digest not in source_hashes,
                f"task {task_id} {key}: invalid or duplicate source receipt digest")
        source_hashes.add(digest)
    require(set(lookup) == set(RUN_KEYS), f"task {task_id}: missing runs")
    require({t["output"] for t in task["trials"]} == set(outputs), f"task {task_id}: unused output")
    return lookup


def first_difference(left, right):
    for index, (a, b) in enumerate(zip(left, right), 1):
        if a != b:
            return str(index)
    return "" if len(left) == len(right) else str(min(len(left), len(right)) + 1)


def show_task(task):
    print(f"\nTask {task['task_id']}\n\nPrompt\n{task['prompt']}\n")
    print("Platform  Run  Strict grade  Seconds  Answer")
    trials = {(row["platform"], row["run"]): row for row in task["trials"]}
    labels = {"mac": "Mac", "a100": "A100"}
    for platform, run in RUN_KEYS:
        row = trials[platform, run]
        ref = row["output"]
        grade = "pass" if task["outputs"][ref]["strict_pass"] else "fail"
        print(f"{labels[platform]:<8}  {run:>3}  {grade:<12}  {row['seconds']:>7.3f}  {ref}")

    for ref, output in task["outputs"].items():
        producers = []
        for platform in PLATFORMS:
            runs = [str(run) for run in RUNS if trials[platform, run]["output"] == ref]
            if runs:
                producers.append(f"{labels[platform]} runs {', '.join(runs)}")
        print(f"\nAnswer {ref} ({' and '.join(producers)})\n")
        print(output["text"])


def verify(grader, show=None):
    manifest = json.loads((ROOT / "experiment.json").read_text(encoding="utf-8"))
    task_ids = manifest["selection"]["task_ids"]
    require(task_ids == random.Random(manifest["selection"]["seed"]).sample(range(300), 60),
            "task selection disagrees with the seeded draw")
    paths = sorted((ROOT / "tasks").glob("*.json"))
    require([p.name for p in paths] == [f"{n:04d}.json" for n in sorted(task_ids)], "task file set changed")
    if "file_sha256" in manifest:
        digests = manifest["file_sha256"]
        files = [*paths, ROOT / "results.csv"]
        require(set(digests) == {p.relative_to(ROOT).as_posix() for p in files}, "file hash list mismatch")
        for p in files:
            require(sha(p.read_bytes()) == digests[p.relative_to(ROOT).as_posix()], f"{p.name}: file hash mismatch")
    selected_task = None
    computed_rows = {}
    source_hashes = set()
    counts = {
        "tasks": len(paths), "trials": 0, "distinct_outputs": 0, "text_changed": 0,
        "grade_flips": 0, "flip_task_ids": [], "pass_counts": {p: [0, 0, 0] for p in PLATFORMS},
        "within_platform_text_changed_tasks": dict.fromkeys(PLATFORMS, 0),
        "within_platform_grade_changed_tasks": dict.fromkeys(PLATFORMS, 0),
    }
    for path in paths:
        task = json.loads(path.read_text(encoding="utf-8"))
        task_id = task["task_id"]
        if task_id == show:
            selected_task = task
        require(path.stem == f"{task_id:04d}", f"{path.name}: wrong task ID")
        require(task["prompt"] and task["instructions"], f"task {task_id}: missing prompt or instructions")
        check_ids(task["prompt_token_ids"], task["prompt_token_sha256"], f"task {task_id} prompt")
        outputs = task["outputs"]
        for ref, out in outputs.items():
            check_output(task, ref, out, manifest["settings"], grader)
        require(len({out["token_ids_sha256"] for out in outputs.values()}) == len(outputs),
                f"task {task_id}: duplicate output payload")
        lookup = check_trials(task, source_hashes)
        counts["trials"] += len(lookup)
        counts["distinct_outputs"] += len(outputs)
        row = {"task_id": str(task_id), "record": path.relative_to(ROOT).as_posix()}
        for (platform, run), out in lookup.items():
            counts["pass_counts"][platform][run-1] += int(out["strict_pass"])
            row[f"{platform}_run_{run}"] = "pass" if out["strict_pass"] else "fail"
        for platform in PLATFORMS:
            hashes = {lookup[platform, run]["token_ids_sha256"] for run in RUNS}
            require(len(hashes) == 1, f"task {task_id}: {platform} runs differ in generated tokens")
            for field, count in (("text", "within_platform_text_changed_tasks"),
                                 ("strict_pass", "within_platform_grade_changed_tasks")):
                counts[count][platform] += len({lookup[platform, run][field] for run in RUNS}) > 1
        a, b = lookup["mac", 1], lookup["a100", 1]
        text_changed = a["text"] != b["text"]
        flip = a["strict_pass"] != b["strict_pass"]
        counts["text_changed"] += int(text_changed)
        counts["grade_flips"] += int(flip)
        if flip:
            counts["flip_task_ids"].append(task_id)
        row.update(text_changed=str(text_changed).lower(), grade_flip=str(flip).lower(),
                   first_different_token=first_difference(a["token_ids"], b["token_ids"]))
        computed_rows[str(task_id)] = row

    with (ROOT / "results.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == COLUMNS, "results.csv: unexpected columns")
        rows = list(reader)
    require(len(rows) == len(computed_rows) and {r["task_id"] for r in rows} == set(computed_rows),
            "results.csv: duplicate, absent, or unexpected tasks")
    for row in rows:
        require(row == computed_rows[row["task_id"]], f"results.csv: task {row['task_id']} differs")

    for field, value in counts.items():
        require(manifest["counts"][field] == value, f"experiment.json: expected {field} = {value}")
    if show is not None:
        require(selected_task is not None, f"task {show} is outside this 60-task sample; see results.csv for task IDs")
    print(f"Verified {counts['tasks']} tasks, {counts['trials']} trials and {counts['distinct_outputs']} output payloads.")
    print(f"Different text on {counts['text_changed']} tasks. Strict grades flipped on {counts['grade_flips']}.")
    print("Strict passes per run: " + ", ".join(f"{p} {v}" for p, v in counts["pass_counts"].items()))
    if grader is not None:
        print("All strict grades agree with the supplied IFBench grader.")
    if selected_task is not None:
        show_task(selected_task)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grader", type=Path, metavar="PATH",
                        help="IFBench checkout containing evaluation_lib.py, with its dependencies and NLTK data installed")
    parser.add_argument("--show", type=int, metavar="TASK_ID",
                        help="display the original prompt, six measured runs and each distinct answer")
    args = parser.parse_args()
    try:
        verify(load_grader(args.grader) if args.grader else None, args.show)
    except (OSError, ValueError, KeyError, TypeError, LookupError, ImportError, AttributeError) as exc:
        sys.exit(f"Verification failed: {exc}")
