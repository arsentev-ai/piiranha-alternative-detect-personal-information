"""Detect and redact personal data with PII Detector.

    pip install "transformers>=4.56" torch sentencepiece
    python examples/quickstart.py
"""
from transformers import pipeline

detector = pipeline(
    "token-classification",
    model="arsentev-ai/piiranha-alternative-detect-personal-information",
    aggregation_strategy="simple",
    stride=128,  # covers texts longer than 512 tokens with overlapping windows
)


def redact(text, entities):
    """Replace every detected span with its type, e.g. [EMAIL]."""
    for e in sorted(entities, key=lambda e: e["start"], reverse=True):
        start = e["start"]
        while start < e["end"] and text[start].isspace():  # spans may start with the space before a word
            start += 1
        text = text[:start] + f"[{e['entity_group']}]" + text[e["end"]:]
    return text


if __name__ == "__main__":
    texts = [
        "Hi, this is Maria Testova from billing. Call me at 555-0142 or email maria.testova@example.com.",
        "Dear Mr. Daniel Sample, your new card 4111 1111 1111 1111 has been sent to 12 Fake Street, Springfield, IL 62704.",
        "Customer: Jane Roe. Date of birth: 01/02/1980. SSN: 123-45-6789. Username: jroe_test. Password: Hunter2!pass.",
        "Driver license D123-4567-8901 and passport X00000000 belong to Tom Example, 55 Sample Road, Testville 99999.",
    ]
    for t in texts:
        for e in detector(t):
            print(f"  {e['entity_group']:15} {e['word']!r}  {float(e['score']):.3f}")
        print(redact(t, detector(t)), end="\n\n")
