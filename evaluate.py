"""Reproduce the benchmark table of the Piiranha alternative (open MIT model for PII detection).

Downloads the model and the public test sets from Hugging Face, runs the model over every text
and prints, per test set:
  - entities masked: share of gold personal-data spans that are hidden (a span counts as hidden
    when at least 90% of its non-space characters are predicted as any PII class);
  - fully masked: the strict version, a span counts only when 100% of its non-space characters are
    predicted as any PII class;
  - PII precision / recall / F1: character-level, "personal data or not" (spaces ignored);
  - type macro-F1: character-level F1 per PII type, averaged over the types present.

    pip install "transformers>=4.56" torch datasets sentencepiece numpy
    python evaluate.py                                                       # this model
    python evaluate.py --model iiiorg/piiranha-v1-detect-personal-information  # piiranha-v1
    python evaluate.py --model OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1
    python evaluate.py --sets gretel_fin                                     # one set only
    python evaluate.py --sets my_set.jsonl                                   # your own labeled texts

Any token-classification model works: its labels are mapped to the 17 types below by name
(B-/I- prefixes are ignored). Predictions for types a model does not have are simply absent.
"""
import argparse
import ast
import json
import random
import re
import time

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

MODEL = "arsentev-ai/piiranha-alternative-detect-personal-information"

LABELS = ["O", "NAME", "EMAIL", "PHONE", "STREET_ADDRESS", "CITY", "ZIPCODE", "DATE_OF_BIRTH",
          "SSN", "TAX_ID", "ID_NUMBER", "DRIVER_LICENSE", "CREDIT_CARD", "ACCOUNT_NUMBER",
          "USERNAME", "PASSWORD", "IP_ADDRESS", "SECRET"]
L2I = {l: i for i, l in enumerate(LABELS)}
# piiranha-v1 has no IP_ADDRESS and SECRET; "shared" scores leave those two types out
SHARED = [l for l in LABELS[1:] if l not in ("IP_ADDRESS", "SECRET")]

# label names of the test sets and of other models -> the 17 types
MAP = {
    "first_name": "NAME", "last_name": "NAME", "name": "NAME", "GIVENNAME": "NAME", "SURNAME": "NAME",
    "email": "EMAIL", "EMAIL": "EMAIL",
    "phone_number": "PHONE", "fax_number": "PHONE", "TELEPHONENUM": "PHONE",
    "street_address": "STREET_ADDRESS", "address": "STREET_ADDRESS", "STREET": "STREET_ADDRESS", "BUILDINGNUM": "STREET_ADDRESS",
    "city": "CITY", "CITY": "CITY",
    "postcode": "ZIPCODE", "ZIPCODE": "ZIPCODE",
    "date_of_birth": "DATE_OF_BIRTH", "DATEOFBIRTH": "DATE_OF_BIRTH",
    "ssn": "SSN", "SOCIALNUM": "SSN",
    "tax_id": "TAX_ID", "TAXNUM": "TAX_ID",
    "passport_number": "ID_NUMBER", "IDCARDNUM": "ID_NUMBER", "medical_record_number": "ID_NUMBER",
    "health_plan_beneficiary_number": "ID_NUMBER", "employee_id": "ID_NUMBER", "customer_id": "ID_NUMBER",
    "unique_id": "ID_NUMBER", "unique_identifier": "ID_NUMBER", "certificate_license_number": "ID_NUMBER",
    "license_plate": "ID_NUMBER", "vehicle_identifier": "ID_NUMBER",
    "driver_license_number": "DRIVER_LICENSE", "DRIVERLICENSENUM": "DRIVER_LICENSE",
    "credit_debit_card": "CREDIT_CARD", "credit_card_number": "CREDIT_CARD", "CREDITCARDNUMBER": "CREDIT_CARD",
    "cvv": "CREDIT_CARD", "credit_card_security_code": "CREDIT_CARD",
    "account_number": "ACCOUNT_NUMBER", "iban": "ACCOUNT_NUMBER", "bban": "ACCOUNT_NUMBER",
    "bank_routing_number": "ACCOUNT_NUMBER", "ACCOUNTNUM": "ACCOUNT_NUMBER",
    "user_name": "USERNAME", "USERNAME": "USERNAME",
    "password": "PASSWORD", "pin": "PASSWORD", "account_pin": "PASSWORD", "PASSWORD": "PASSWORD",
    "ipv4": "IP_ADDRESS", "ipv6": "IP_ADDRESS", "mac_address": "IP_ADDRESS",
    "api_key": "SECRET", "http_cookie": "SECRET",
}

SETS = {
    "nemotron": "NVIDIA Nemotron-PII, test",
    "gretel_en": "Gretel PII masking EN v1, test",
    "gretel_fin": "Gretel synthetic PII finance, test (EN)",
    "ai4privacy": "ai4privacy pii-masking-400k, validation (EN)",
}


def _parse(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return ast.literal_eval(v)
    return v or []


def _doc(text, spans):
    out = []
    for s, e, lab in spans:
        lab = MAP.get(lab)
        if lab and 0 <= s < e <= len(text):
            out.append((s, e, lab))
    return {"text": text, "spans": out}


def _shuffled(docs, seed=0):
    docs = list(docs)
    random.Random(seed).shuffle(docs)
    return docs


def load_set(name):
    """The fixed evaluation parts used in the model card."""
    from datasets import load_dataset
    docs = []
    if name == "nemotron":
        for r in load_dataset("nvidia/Nemotron-PII", split="test"):
            docs.append(_doc(r["text"], [(x["start"], x["end"], x["label"]) for x in _parse(r["spans"])]))
        return _shuffled(docs)[3000:8000]  # 5,000 texts: items 3000-8000 after a seeded shuffle
    if name == "gretel_en":
        for r in load_dataset("gretelai/gretel-pii-masking-en-v1", split="test"):
            t, sp = r["text"], []
            for ent in _parse(r["entities"]):
                val, types = ent.get("entity"), ent.get("types") or []
                if not val or not types:
                    continue
                typ = next((x for x in types if x in MAP), types[0])
                for m in re.finditer(re.escape(val), t):
                    sp.append((m.start(), m.end(), typ))
            docs.append(_doc(t, sp))
        return docs  # all 5,000 texts
    if name == "gretel_fin":
        for r in load_dataset("gretelai/synthetic_pii_finance_multilingual", split="test"):
            if r["language"] == "English":
                docs.append(_doc(r["generated_text"], [(x["start"], x["end"], x["label"]) for x in _parse(r["pii_spans"])]))
        return _shuffled(docs)[1::2]  # every second English text after a seeded shuffle (1,481 texts)
    if name == "ai4privacy":
        for r in load_dataset("ai4privacy/pii-masking-400k", split="validation"):
            if r["language"] == "en":
                docs.append(_doc(r["source_text"], [(x["start"], x["end"], x["label"]) for x in _parse(r["privacy_mask"])]))
        return _shuffled(docs)[:5000]  # 5,000 English texts
    if name.endswith(".jsonl"):  # your own set: {"text": ..., "spans": [[start, end, TYPE], ...]} per line
        return [{"text": d["text"], "spans": [tuple(s) for s in d["spans"]]} for d in map(json.loads, open(name))]
    raise ValueError(name)


def model_label_map(model):
    m = {}
    for i, lab in model.config.id2label.items():
        base = re.sub(r"^[BIES]-", "", lab)
        m[int(i)] = None if base == "O" else (base if base in L2I else MAP.get(base))
    return m


@torch.no_grad()
def predict_chars(model, tok, texts, label_map, device, max_len=512, stride=128, bs=16):
    """Sliding windows of 512 tokens; token probabilities are summed per character."""
    enc = tok(texts, truncation=True, max_length=max_len, stride=stride, return_overflowing_tokens=True,
              return_offsets_mapping=True, padding=False)
    sample_map = enc["overflow_to_sample_mapping"]
    votes = [np.zeros((len(t), len(LABELS)), dtype=np.float32) for t in texts]
    proj = np.zeros((model.config.num_labels, len(LABELS)), dtype=np.float32)
    for mid, ours in label_map.items():
        proj[mid, L2I[ours] if ours else 0] = 1.0
    for i in range(0, len(enc["input_ids"]), bs):
        chunk = range(i, min(i + bs, len(enc["input_ids"])))
        feats = [{"input_ids": enc["input_ids"][j], "attention_mask": enc["attention_mask"][j]} for j in chunk]
        batch = tok.pad(feats, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            probs = model(**batch).logits.float().softmax(-1).cpu().numpy() @ proj
        for k, j in enumerate(chunk):
            v = votes[sample_map[j]]
            for t, (s, e) in enumerate(enc["offset_mapping"][j]):
                if e > s:
                    v[s:e] += probs[k, t]
    outs = []
    for v in votes:
        a = v.argmax(-1).astype(np.int16)
        a[v.sum(-1) == 0] = 0
        outs.append(a)
    return outs


def score(docs, preds, classes=None):
    classes = classes or LABELS[1:]
    keep = [L2I[c] for c in classes]
    tp = fp = fn = 0
    per = {c: [0, 0, 0] for c in classes}
    ent_total = ent_found = ent_full = 0
    for d, p in zip(docs, preds):
        g = np.zeros(len(d["text"]), dtype=np.int16)
        for s, e, lab in d["spans"]:
            g[s:e] = L2I[lab]
        ws = np.array([ch.isspace() for ch in d["text"]], dtype=bool)
        ignore = ws | ((g > 0) & ~np.isin(g, keep))
        p = p.copy()
        p[~np.isin(p, keep + [0])] = 0
        m = ~ignore
        gb, pb = g[m] > 0, p[m] > 0
        tp += int((gb & pb).sum()); fp += int((~gb & pb).sum()); fn += int((gb & ~pb).sum())
        gm, pm = g[m], p[m]
        for c in classes:
            ci = L2I[c]
            per[c][0] += int(((gm == ci) & (pm == ci)).sum())
            per[c][1] += int(((gm != ci) & (pm == ci)).sum())
            per[c][2] += int(((gm == ci) & (pm != ci)).sum())
        for s, e, lab in d["spans"]:
            if lab not in classes:
                continue
            nonws = ~ws[s:e]
            if nonws.sum() == 0:
                continue
            ent_total += 1
            hit = p[s:e][nonws] > 0
            ent_found += int(hit.mean() >= 0.9)
            ent_full += int(hit.all())
    f = lambda tp, fp, fn: (2 * tp / (2 * tp + fp + fn)) if tp else 0.0
    pc = {c: f(*per[c]) for c in classes if per[c][0] + per[c][2] > 0}
    return {"entity_masked": ent_found / max(ent_total, 1), "entity_masked_full": ent_full / max(ent_total, 1),
            "pii_f1": f(tp, fp, fn),
            "pii_precision": tp / max(tp + fp, 1), "pii_recall": tp / max(tp + fn, 1),
            "macro_f1": float(np.mean(list(pc.values()))) if pc else 0.0, "entities": ent_total,
            "per_class_f1": pc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--sets", nargs="+", default=list(SETS), help="nemotron gretel_en gretel_fin ai4privacy or a .jsonl file")
    ap.add_argument("--shared", action="store_true", help="score only the 15 types piiranha-v1 also has")
    ap.add_argument("--json", help="write the full scores (with per-type F1) to this file")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForTokenClassification.from_pretrained(a.model, dtype=torch.float32).to(dev).eval()
    lm = model_label_map(model)
    print(f"{a.model}  ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, {dev})")
    print(f"{'test set':46} {'texts':>6} {'spans':>7}  hidden  full    PII-P   PII-R   PII-F1  type-F1")
    res = {}
    for s in a.sets:
        docs = load_set(s)
        t0 = time.time()
        preds = predict_chars(model, tok, [d["text"] for d in docs], lm, dev)
        r = score(docs, preds, SHARED if a.shared else None)
        res[s] = dict(r, docs=len(docs), sec=round(time.time() - t0, 1))
        print(f"{SETS.get(s, s):46} {len(docs):6} {r['entities']:7}  {r['entity_masked']:.3f}   {r['entity_masked_full']:.3f}   {r['pii_precision']:.3f}   {r['pii_recall']:.3f}   {r['pii_f1']:.3f}   {r['macro_f1']:.3f}", flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
