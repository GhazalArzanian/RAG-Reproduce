#!/usr/bin/env python3
"""
Parse DPR JSON files to extract answers for end-to-end evaluation.
Creates answer files in both 'qa' and 'ans' formats.
"""

import argparse
import json
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(
        description="Extract answers from DPR JSON files for e2e evaluation"
    )
    parser.add_argument(
        "--src_path",
        type=str,
        required=True,
        help="Path to raw DPR JSON file (e.g., biencoder-nq-dev.json)",
    )
    parser.add_argument(
        "--output_qa",
        type=str,
        help="Output path for 'qa' format: question [TAB] answer_list",
    )
    parser.add_argument(
        "--output_ans",
        type=str,
        help="Output path for 'ans' format: one answer per line",
    )
    args = parser.parse_args()

    if not args.output_qa and not args.output_ans:
        parser.error("At least one of --output_qa or --output_ans must be specified")

    with open(args.src_path, "r") as src_file:
        dpr_records = json.load(src_file)

    qa_lines = []
    ans_lines = []

    for dpr_record in tqdm(dpr_records, desc="Processing records"):
        question = dpr_record["question"]
        answers = dpr_record["answers"]

        # For 'qa' format: question [TAB] ['answer1', 'answer2', ...]
        if args.output_qa:
            qa_lines.append(f"{question}\t{answers}\n")

        # For 'ans' format: take the first answer
        if args.output_ans:
            # Use the first answer as the canonical answer
            ans_lines.append(f"{answers[0]}\n" if answers else "\n")

    if args.output_qa:
        with open(args.output_qa, "w") as qa_file:
            qa_file.writelines(qa_lines)
        print(f"Created QA format file: {args.output_qa} ({len(qa_lines)} lines)")

    if args.output_ans:
        with open(args.output_ans, "w") as ans_file:
            ans_file.writelines(ans_lines)
        print(f"Created ANS format file: {args.output_ans} ({len(ans_lines)} lines)")


if __name__ == "__main__":
    main()
