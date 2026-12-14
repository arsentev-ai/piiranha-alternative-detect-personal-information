"""Use PII Detector inside Microsoft Presidio as a custom recognizer.

The model replaces Presidio's spaCy NER for context-dependent data (names, addresses, usernames,
passwords, secrets); Presidio's built-in pattern recognizers stay on for structured numbers
(credit cards with the Luhn check, IBANs, emails, phones, IPs). Presidio merges both.

No spaCy model download is needed: the model does the NER, so Presidio runs with its
NoOpNlpEngine (pattern recognizers then work without context-word boosting). If you already use
a spaCy pipeline with Presidio, pass your own nlp_engine instead and remove its SpacyRecognizer.

    pip install "transformers>=4.56" torch sentencepiece "presidio-analyzer>=2.2.366"   # NoOpNlpEngine
    python examples/presidio_recognizer.py
"""
import warnings

from presidio_analyzer import AnalyzerEngine, EntityRecognizer, RecognizerResult
from presidio_analyzer.nlp_engine import NoOpNlpEngine
from transformers import pipeline

# NoOpNlpEngine warns that context words cannot be read from the text; expected here
warnings.filterwarnings("ignore", message="LemmaContextAwareEnhancer")

MODEL = "arsentev-ai/piiranha-alternative-detect-personal-information"

# model types -> Presidio entity names (types without a Presidio counterpart keep their own name)
TO_PRESIDIO = {
    "NAME": "PERSON", "EMAIL": "EMAIL_ADDRESS", "PHONE": "PHONE_NUMBER", "CITY": "LOCATION",
    "STREET_ADDRESS": "STREET_ADDRESS", "ZIPCODE": "ZIPCODE", "DATE_OF_BIRTH": "DATE_OF_BIRTH",
    "SSN": "US_SSN", "TAX_ID": "TAX_ID", "ID_NUMBER": "ID_NUMBER", "DRIVER_LICENSE": "US_DRIVER_LICENSE",
    "CREDIT_CARD": "CREDIT_CARD", "ACCOUNT_NUMBER": "ACCOUNT_NUMBER", "USERNAME": "USERNAME",
    "PASSWORD": "PASSWORD", "IP_ADDRESS": "IP_ADDRESS", "SECRET": "SECRET",
}


class PIIDetectorRecognizer(EntityRecognizer):
    def __init__(self, model=MODEL, min_score=0.5):
        self.min_score = min_score
        self.detector = pipeline("token-classification", model=model, aggregation_strategy="simple", stride=128)
        super().__init__(supported_entities=sorted(set(TO_PRESIDIO.values())), name="PIIDetector",
                         supported_language="en")

    def load(self):
        pass  # the pipeline is created in __init__

    def analyze(self, text, entities, nlp_artifacts=None):
        results = []
        for e in self.detector(text):
            entity = TO_PRESIDIO.get(e["entity_group"], e["entity_group"])
            start = e["start"]
            while start < e["end"] and text[start].isspace():  # spans may start with the space before a word
                start += 1
            if entity in entities and float(e["score"]) >= self.min_score and start < e["end"]:
                results.append(RecognizerResult(entity, start, e["end"], float(e["score"])))
        return results


def build_analyzer():
    nlp_engine = NoOpNlpEngine(models=[{"lang_code": "en", "model_name": "none"}])  # no spaCy model
    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
    analyzer.registry.add_recognizer(PIIDetectorRecognizer())
    return analyzer


if __name__ == "__main__":
    analyzer = build_analyzer()
    text = ("Refund to card 4111-1111-1111-1111 for Jane Roe, account GB82 WEST 1234 5698 7654 32. "
            "Ticket from user jroe_test (10.0.0.12): my API key api_key=FAKEKEY0000000000abcd stopped working.")
    for r in sorted(analyzer.analyze(text=text, language="en"), key=lambda r: r.start):
        print(f"{r.entity_type:15} {text[r.start:r.end]!r:32} {r.score:.2f}  "
              f"{r.recognition_metadata['recognizer_name']}")
