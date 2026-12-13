"""Recommended production setup: PII Detector + deterministic patterns.

The model finds names, addresses, emails, usernames, secrets and other context-dependent data.
Structured numbers with a checksum or a fixed format (payment cards, IBANs) are cheap to catch
with patterns as well, so a miss by the model does not leak them. Spans from both are merged.

    pip install "transformers>=4.56" torch sentencepiece
    python examples/hybrid_redact.py
"""
import re

from transformers import pipeline

MODEL = "arsentev-ai/piiranha-alternative-detect-personal-information"


def luhn_ok(digits):
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def pattern_spans(text):
    spans = []
    for m in re.finditer(r"\b\d(?:[ -]?\d){12,18}\b", text):  # payment card numbers, checked with Luhn
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and luhn_ok(digits):
            spans.append((m.start(), m.end(), "CREDIT_CARD"))
    for m in re.finditer(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b", text):  # IBAN
        spans.append((m.start(), m.end(), "ACCOUNT_NUMBER"))
    return spans


def merge(spans):
    """Join overlapping spans; the earlier span keeps its type."""
    out = []
    for s, e, t in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e), out[-1][2])
        else:
            out.append((s, e, t))
    return out


def redact(text, detector):
    spans = []
    for e in detector(text):
        s = e["start"]
        while s < e["end"] and text[s].isspace():
            s += 1
        spans.append((s, e["end"], e["entity_group"]))
    spans = merge(spans + pattern_spans(text))
    for s, e, t in reversed(spans):
        text = text[:s] + f"[{t}]" + text[e:]
    return text


if __name__ == "__main__":
    detector = pipeline("token-classification", model=MODEL, aggregation_strategy="simple", stride=128)
    texts = [
        "Refund to card 4111-1111-1111-1111 for Jane Roe, account GB82 WEST 1234 5698 7654 32.",
        "Ticket from user jroe_test (10.0.0.12): my API key api_key=FAKEKEY0000000000abcd stopped working.",
    ]
    for t in texts:
        print(redact(t, detector))
