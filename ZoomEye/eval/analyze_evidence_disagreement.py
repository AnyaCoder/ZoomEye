import argparse
import json
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


DISAGREEMENT_TAGS: Tuple[str, ...] = (
    "vlm_yes_langsam_empty",
    "vlm_no_langsam_box",
    "vlm_yes_low_langsam_score",
    "agreement_or_unflagged",
)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as file_obj:
        for line_index, line in enumerate(file_obj):
            clean_line = line.strip()
            if clean_line == "":
                continue
            row = json.loads(clean_line)
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_index + 1} in {path} is not a JSON object.")
            rows.append(row)
    return rows


def mean_percent(values: Sequence[bool]) -> float:
    if len(values) == 0:
        return 0.0
    return float(100.0 * np.mean(values))


def summarize_answers(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_test_type: Dict[str, List[bool]] = {}
    all_correct: List[bool] = []
    disagreement_counts = {tag: 0 for tag in DISAGREEMENT_TAGS}
    reviewed_candidate_count = 0
    selected_candidate_count = 0
    empty_selection_count = 0
    policy = None

    for row in rows:
        test_type = str(row.get("test_type", "unknown"))
        correct = row.get("output") == 0
        all_correct.append(correct)
        if test_type not in by_test_type:
            by_test_type[test_type] = []
        by_test_type[test_type].append(correct)

        evidence_memory = row.get("evidence_memory")
        if not isinstance(evidence_memory, dict):
            continue
        row_policy = evidence_memory.get("policy")
        if row_policy is not None:
            policy = str(row_policy)
        reviewed_candidate_count += int(evidence_memory.get("reviewed_count", 0))
        selected_candidate_count += int(evidence_memory.get("selected_count", 0))
        if bool(evidence_memory.get("empty_selection", False)):
            empty_selection_count += 1
        row_disagreement_counts = evidence_memory.get("disagreement_counts")
        if isinstance(row_disagreement_counts, dict):
            for tag in DISAGREEMENT_TAGS:
                disagreement_counts[tag] += int(row_disagreement_counts.get(tag, 0))

    return {
        "policy": policy,
        "num_rows": len(rows),
        "accuracy": mean_percent(all_correct),
        "accuracy_by_test_type": {
            test_type: mean_percent(values)
            for test_type, values in sorted(by_test_type.items())
        },
        "reviewed_candidate_count": reviewed_candidate_count,
        "selected_candidate_count": selected_candidate_count,
        "empty_selection_count": empty_selection_count,
        "disagreement_counts": disagreement_counts,
    }


def parse_answer_spec(raw_spec: str) -> Tuple[str, str]:
    if "=" not in raw_spec:
        raise ValueError(f"Answer spec must be NAME=PATH, got {raw_spec}.")
    name, path = raw_spec.split("=", 1)
    clean_name = name.strip()
    clean_path = path.strip()
    if clean_name == "" or clean_path == "":
        raise ValueError(f"Answer spec must contain non-empty NAME and PATH, got {raw_spec}.")
    return clean_name, clean_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="append", required=True, help="NAME=PATH jsonl answer file. Repeat for multiple runs.")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    summaries: Dict[str, Dict[str, Any]] = {}
    for raw_spec in args.answers:
        name, path = parse_answer_spec(raw_spec)
        rows = read_jsonl(path)
        summaries[name] = summarize_answers(rows)

    print(json.dumps(summaries, indent=2, sort_keys=True))
    if args.output_json is not None:
        with open(args.output_json, "w", encoding="utf-8") as file_obj:
            json.dump(summaries, file_obj, indent=2, sort_keys=True)
            file_obj.write("\n")


if __name__ == "__main__":
    main()
