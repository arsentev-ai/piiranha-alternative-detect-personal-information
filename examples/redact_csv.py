"""Run PII Detector over a CSV file of your own texts.

Writes a copy of the CSV with a redacted column and prints how many spans of each type were found,
so you can check the model on your data before using it.

    pip install "transformers>=4.56" torch sentencepiece
    python examples/redact_csv.py my_texts.csv --column text --out my_texts_redacted.csv

To measure precision / recall / F1 on texts you have labeled yourself, save them as JSON lines
({"text": ..., "spans": [[start, end, "TYPE"], ...]}) and run: python evaluate.py --sets my_set.jsonl
"""
import argparse
import collections
import csv
import sys

from transformers import pipeline

MODEL = "arsentev-ai/piiranha-alternative-detect-personal-information"


def redact(text, entities):
    """Replace every detected span with its type, e.g. [EMAIL]."""
    for e in sorted(entities, key=lambda e: e["start"], reverse=True):
        start = e["start"]
        while start < e["end"] and text[start].isspace():
            start += 1
        text = text[:start] + f"[{e['entity_group']}]" + text[e["end"]:]
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--column", default="text", help="column with the text to check")
    ap.add_argument("--out", help="output CSV (default: <input>_redacted.csv)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--min-score", type=float, default=0.0, help="drop spans below this score")
    a = ap.parse_args()

    detector = pipeline("token-classification", model=a.model, aggregation_strategy="simple", stride=128)
    with open(a.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or a.column not in rows[0]:
        sys.exit(f"column {a.column!r} not found in {a.csv}")

    counts = collections.Counter()
    texts = [r[a.column] or "" for r in rows]
    for r, text, ents in zip(rows, texts, detector(texts, batch_size=16)):
        ents = [e for e in ents if float(e["score"]) >= a.min_score]
        counts.update(e["entity_group"] for e in ents)
        r[a.column + "_redacted"] = redact(text, ents)

    out = a.out or a.csv.rsplit(".", 1)[0] + "_redacted.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")
    for typ, n in counts.most_common():
        print(f"  {typ:15} {n}")


if __name__ == "__main__":
    main()
