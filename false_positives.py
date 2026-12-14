"""False positives on clean text: how often the model marks something in text without personal data.

Clean set: Few-NERD (Wikipedia sentences with human entity labels, CC BY-SA 4.0), supervised test
split, sentences of 10+ tokens in which no entity of any kind is labeled (no person, location,
organization, product, event, ...). Tokens are joined back into plain text.

    pip install -r requirements.txt
    python false_positives.py                     # this model
    python false_positives.py --model iiiorg/piiranha-v1-detect-personal-information

Prints the share of sentences where anything is marked as personal data, the share of non-space
characters marked, and the marked types. Uses the same character-level prediction as evaluate.py.
"""
import argparse
import collections
import re

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from evaluate import LABELS, MODEL, model_label_map, predict_chars


def clean_sentences(min_tokens=10):
    from datasets import load_dataset
    out = []
    for r in load_dataset("DFKI-SLT/few-nerd", "supervised", split="test"):
        if len(r["tokens"]) >= min_tokens and not any(r["ner_tags"]):
            t = " ".join(r["tokens"])
            t = re.sub(r" ([,.;:!?)%'])", r"\1", t).replace("( ", "(")
            out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--show", type=int, default=0, help="print this many flagged sentences")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForTokenClassification.from_pretrained(a.model, dtype=torch.float32).to(dev).eval()
    texts = clean_sentences()
    preds = predict_chars(model, tok, texts, model_label_map(model), dev)
    flagged, chars, marked, types = [], 0, 0, collections.Counter()
    for t, p in zip(texts, preds):
        nonws = np.array([not ch.isspace() for ch in t])
        chars += int(nonws.sum())
        hit = (p > 0) & nonws
        marked += int(hit.sum())
        if hit.any():
            flagged.append(t)
            for lab in set(p[hit].tolist()):
                types[LABELS[lab]] += 1
    print(f"{a.model}")
    print(f"clean sentences: {len(texts)}")
    print(f"sentences with any span marked: {len(flagged)} ({len(flagged) / len(texts):.2%})")
    print(f"non-space characters marked: {marked} of {chars} ({marked / chars:.3%})")
    print("marked types (sentences):", ", ".join(f"{k} {v}" for k, v in types.most_common()))
    for t in flagged[:a.show]:
        print("  ", t)


if __name__ == "__main__":
    main()
