<p align="center">
  <img alt="PII Detector by Evgenii Arsentev: open MIT alternative to Piiranha-v1 for detecting and redacting personal information" src="assets/banner.png" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/arsentev-ai/piiranha-alternative-detect-personal-information"><img alt="Model on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-piiranha--alternative--detect--personal--information-d6ac54?labelColor=16203a"></a>
  <a href="LICENSE"><img alt="License: MIT for code and weights" src="https://img.shields.io/badge/license-MIT%20(code%20%2B%20weights)-d6ac54?labelColor=16203a"></a>
  <a href="CHANGELOG.md"><img alt="Version 1.0.1" src="https://img.shields.io/badge/version-1.0.1-d6ac54?labelColor=16203a"></a>
  <img alt="Language: English" src="https://img.shields.io/badge/language-English-d6ac54?labelColor=16203a">
  <img alt="71M parameters" src="https://img.shields.io/badge/size-71M%20params-d6ac54?labelColor=16203a">
  <img alt="Weights: safetensors" src="https://img.shields.io/badge/weights-safetensors-d6ac54?labelColor=16203a">
  <img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-d6ac54?labelColor=16203a&logo=python&logoColor=white">
  <a href="https://doi.org/10.5281/zenodo.25155040"><img alt="DOI 10.5281/zenodo.25155040" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25155040-d6ac54?labelColor=16203a"></a>
</p>

# PII Detector — MIT-licensed alternative to Piiranha-v1 for detecting and redacting personal data

**PII Detector is an open token-classification model (DeBERTa-v3, 71M parameters) that finds 17 types of personal data in English text, so you can redact it before the text reaches logs, analytics, a third-party API or an LLM. It replaces [Piiranha-v1](https://huggingface.co/iiiorg/piiranha-v1-detect-personal-information), which is licensed CC BY-NC-ND 4.0 and cannot be used commercially. Code and weights here are MIT.**

**Why use it**

- **Commercial use allowed.** MIT for the code and the weights; Piiranha-v1 is CC BY-NC-ND 4.0 (non-commercial, no derivatives).
- **Small and fast.** 4× smaller and 3.9× faster on CPU than Piiranha-v1 (71M vs 278M parameters, 49.3 vs 12.7 texts/s); 2× smaller and 1.5× faster than OpenMed PII Small (141M, 32.1 texts/s). Runs on a CPU without a GPU.
- **Fewer false alarms on the cleanest outside test.** On ai4privacy, which neither this model nor OpenMed was trained on, character-level PII F1 is **0.723** vs 0.675 for OpenMed PII Small (precision 0.626 vs 0.547, recall 0.855 vs 0.883).
- **Hides more personal data than Piiranha-v1 on 4 of 5 test sets.** The fifth, ai4privacy, is Piiranha-v1's own training data.
- **17 types including `SECRET` and `IP_ADDRESS`** (API keys, tokens, IPs), which Piiranha-v1 does not have: useful in front of LLM gateways, in log pipelines and in support-ticket tooling.

| | This model | Piiranha-v1 | OpenMed PII Small |
|---|---|---|---|
| License | **MIT** | CC BY-NC-ND 4.0 | Apache-2.0 |
| Parameters | **71M** | 278M | 141M |
| CPU speed, texts/s | **49.3** | 12.7 | 32.1 |
| Secrets and IP addresses | yes | no | yes |

**Accuracy at a glance** (character-level PII F1, with who trained on each set; on ai4privacy this model is best among the models that did not train on it):

| Test set | Seen in training by this model | Seen in training by competitors | This model | OpenMed PII Small | Piiranha-v1 |
|---|---|---|---|---|---|
| ai4privacy, validation (cleanest outside test) | no | Piiranha-v1 (its training data) | 0.723 | 0.675 | 0.955 |
| Nemotron-PII, test | train split only | OpenMed (train split) | **0.994** | 0.986 | 0.724 |
| Gretel PII EN, test | train split only | no | **0.995** | 0.946 | 0.740 |
| Gretel PII finance, test (EN) | train split only | no | **0.941** | 0.796 | 0.676 |
| Held-out business test (725 texts, not public) | no; same generator family as part of training | no | **0.997** | 0.980 | 0.751 |
| Clean text, no labeled entities (3,896 Wikipedia sentences) | no | — | marks something in 4.0% of sentences, 0.42% of characters ([details](#strict-checks-full-spans-and-clean-text)) | — | — |

Precision, recall, the share of spans hidden and per-type scores are in [Benchmarks](#benchmarks).

English only. Like any statistical detector it misses some spans: in production, pair it with patterns for structured numbers ([recommended setup](#use-in-production)) and do not use it as the only compliance control ([limitations](#limitations)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-hidden-dark.svg">
    <img alt="Share of personal data hidden on five test sets. This model: 0.992, 0.994, 0.919, 0.827, 0.995. OpenMed PII Small: 0.984, 0.888, 0.715, 0.825, 0.962. Piiranha-v1: 0.662, 0.531, 0.385, 0.947, 0.537." src="assets/chart-hidden-light.svg" width="100%">
  </picture>
</p>

---

## Quick start

```bash
pip install "transformers>=4.56" torch sentencepiece
```

```python
from transformers import pipeline

detector = pipeline(
    "token-classification",
    model="arsentev-ai/piiranha-alternative-detect-personal-information",
    aggregation_strategy="simple",
)

text = "Hi, this is Maria Testova from billing. Call me at 555-0142 or email maria.testova@example.com."
for e in detector(text):
    print(e["entity_group"], repr(e["word"]), round(float(e["score"]), 3), e["start"], e["end"])
```

Output:

```text
NAME 'Maria Testova' 1.0 11 25
PHONE '555-0142' 1.0 50 59
EMAIL 'maria.testova@example.com' 1.0 68 94
```

Redact the text by replacing each span with its type:

```python
def redact(text, entities):
    """Replace every detected span with its type, e.g. [EMAIL]."""
    for e in sorted(entities, key=lambda e: e["start"], reverse=True):
        start = e["start"]
        while start < e["end"] and text[start].isspace():  # spans may start with the space before a word
            start += 1
        text = text[:start] + f"[{e['entity_group']}]" + text[e["end"]:]
    return text


print(redact(text, detector(text)))
# Hi, this is [NAME] from billing. Call me at [PHONE] or email [EMAIL].
```

Texts longer than 512 tokens: add `stride=128` and the pipeline will cover the whole text with overlapping windows:

```python
detector = pipeline(
    "token-classification",
    model="arsentev-ai/piiranha-alternative-detect-personal-information",
    aggregation_strategy="simple",
    stride=128,
)
```

The same code is in [`examples/quickstart.py`](examples/quickstart.py).

Pin the exact model revision for production, e.g. Hugging Face commit `bd1febcdd50387aaa91c0a0a3d58726960553652` (2026-12-13, weights 1.0.0; check the downloaded file against the SHA-256 under Requirements):

```python
detector = pipeline(
    "token-classification",
    model="arsentev-ai/piiranha-alternative-detect-personal-information",
    revision="bd1febcdd50387aaa91c0a0a3d58726960553652",
    aggregation_strategy="simple",
)
```

## Examples

Real outputs of the model (all people, numbers and addresses below are made up):

| Input | Redacted by the model |
|---|---|
| Dear Mr. Daniel Sample, your new card 4111 1111 1111 1111 has been sent to 12 Fake Street, Springfield, IL 62704. | Dear [NAME], your new card [CREDIT_CARD] has been sent to [STREET_ADDRESS], [CITY], IL [ZIPCODE]. |
| Customer: Jane Roe. Date of birth: 01/02/1980. SSN: 123-45-6789. Username: jroe_test. Password: Hunter2!pass. | Customer: [NAME]. Date of birth: [DATE_OF_BIRTH]. SSN: [SSN]. Username: [USERNAME]. Password: [PASSWORD]. |
| Driver license D123-4567-8901 and passport X00000000 belong to Tom Example, 55 Sample Road, Testville 99999. | Driver license [DRIVER_LICENSE] and passport [ID_NUMBER] belong to [NAME], [STREET_ADDRESS], [CITY] [ZIPCODE]. |

---

## Benchmarks

**Metrics.** *Hidden*: share of gold personal-data spans that end up masked; a span counts as hidden when at least 90% of its non-space characters are predicted as personal data of any type (a recall-style metric: it does not check the type and does not penalize extra masking). *Fully hidden*: the strict version, 100% of the non-space characters must be masked. *Precision / recall / F1*: character level, "personal data or not", spaces ignored; precision drops when the model masks text that is not personal data. *Type F1*: character-level F1 per type, averaged over the types present in the set (macro). All test sets were scored once, on fixed parts, with the same code for every model ([`evaluate.py`](evaluate.py)); raw numbers are in [`results.json`](results.json).

Who trained on what: **Piiranha-v1** was trained on ai4privacy. **OpenMed PII** models were trained on NVIDIA Nemotron-PII. **This model** was trained on the training splits of Nemotron-PII, Gretel PII EN and Gretel PII finance plus synthetic business texts ([data and licenses](#data-and-licenses)); it never saw any test split, and it never saw ai4privacy.

### 1. Outside this model's training data: ai4privacy (cleanest comparison)

ai4privacy pii-masking-400k, validation, English: 5,000 texts, 5,864 spans. Neither this model nor OpenMed was trained on it.

| Model | Hidden | Precision | Recall | F1 | Type F1 |
|---|---|---|---|---|---|
| **This model** | **0.827** | **0.626** | 0.855 | **0.723** | **0.623** |
| OpenMed PII Small | 0.825 | 0.547 | **0.883** | 0.675 | 0.536 |
| OpenMed PII Large | 0.771 | 0.560 | 0.821 | 0.666 | 0.553 |
| Piiranha-v1 \* | 0.947 | 0.957 | 0.953 | 0.955 | 0.898 |

\* Piiranha-v1 was trained on ai4privacy, so this is not a held-out result for it. Among the models that did not train on it, this model has the best hidden share, precision, F1 and type F1; OpenMed PII Small has slightly higher character recall. Weak types on this set are listed in [per-type scores](#performance-by-pii-type) and [limitations](#limitations).

### 2. Nemotron-PII: both this model and OpenMed trained on its training split

NVIDIA Nemotron-PII, test: 5,000 texts, 22,739 spans.

| Model | Hidden | Precision | Recall | F1 | Type F1 |
|---|---|---|---|---|---|
| **This model** ‡ | **0.992** | **0.993** | **0.995** | **0.994** | **0.983** |
| OpenMed PII Small \* | 0.984 | 0.980 | 0.991 | 0.986 | 0.963 |
| OpenMed PII Large \* | 0.979 | 0.986 | 0.987 | 0.987 | 0.966 |
| Piiranha-v1 | 0.662 | 0.899 | 0.605 | 0.724 | 0.616 |

‡ / \* trained on the training split of this dataset (all models are scored on its test split). This is a fair comparison between this model and OpenMed, but in-domain for both; Piiranha-v1 never saw this data.

### 3. In-domain for this model only: Gretel sets and the held-out business test

This model saw the training splits of the two Gretel sets (never their test splits); the other models did not, so part of the lead here comes from data, not only from the model. The held-out business test (725 English texts) was written for this evaluation by the same generator family as part of the training texts: 0 exact and 0 near-duplicate overlaps with training, but it is not public.

| Model | Gretel EN: hidden / F1 | Gretel finance: hidden / F1 | Held-out business: hidden / F1 |
|---|---|---|---|
| **This model** ‡ | **0.994** / **0.995** | **0.919** / **0.941** | **0.995** / **0.997** |
| OpenMed PII Small | 0.888 / 0.946 | 0.715 / 0.796 | 0.962 / 0.980 |
| OpenMed PII Large | 0.869 / 0.940 | 0.677 / 0.826 | 0.941 / 0.976 |
| Piiranha-v1 | 0.531 / 0.740 | 0.385 / 0.676 | 0.537 / 0.751 |

Test sets: Gretel PII masking EN v1 test (5,000 texts, 19,053 spans), Gretel synthetic PII finance test, English (1,481 texts, 4,982 spans), held-out business test (725 texts, 2,026 spans).

<details>
<summary><b>Precision, recall and type F1 on the in-domain sets</b></summary>

| Model | Gretel EN P / R / type F1 | Gretel finance P / R / type F1 | Held-out business P / R / type F1 |
|---|---|---|---|
| **This model** | 0.994 / 0.996 / 0.971 | 0.941 / 0.940 / 0.907 | 0.998 / 0.996 / 0.994 |
| OpenMed PII Small | 0.960 / 0.932 / 0.764 | 0.762 / 0.833 / 0.523 | 0.984 / 0.977 / 0.875 |
| OpenMed PII Large | 0.959 / 0.921 / 0.773 | 0.829 / 0.822 / 0.621 | 0.989 / 0.963 / 0.866 |
| Piiranha-v1 | 0.952 / 0.605 / 0.466 | 0.843 / 0.564 / 0.477 | 0.979 / 0.610 / 0.587 |

Piiranha-v1 has no `IP_ADDRESS` and `SECRET` types. Scores on the 15 types it shares with this model are in [`results.json`](results.json) (`shared_15_types`); they do not change the picture.

</details>

### Strict checks: full spans and clean text

**Fully hidden spans.** Re-run of [`evaluate.py`](evaluate.py) for v1.0.1 (CPU, float32), this model only:

| Test set | Hidden (≥90% of characters) | Fully hidden (100%) |
|---|---|---|
| ai4privacy | 0.827 | 0.824 |
| Nemotron-PII | 0.992 | 0.992 |
| Gretel PII EN | 0.994 | 0.994 |
| Gretel PII finance | 0.920 | 0.916 |

Partially masked spans are rare: the strict number is at most 0.004 lower. Competitors were not re-run for this column.

**False positives on clean text.** [`false_positives.py`](false_positives.py) runs the model on 3,896 sentences from the [Few-NERD](https://huggingface.co/datasets/DFKI-SLT/few-nerd) supervised test split (Wikipedia, CC BY-SA 4.0) that have 10+ tokens and no labeled entity of any kind. Result: something is marked in **157 sentences (4.03%)**, **0.42%** of non-space characters (types: `NAME` 78 sentences, `CITY` 35, `DATE_OF_BIRTH` 18, `ZIPCODE` 11, other types 22). This is an upper bound: in a manual check of the first 40 flagged sentences, 27 contain a person or place name that Few-NERD left unlabeled (e.g. "Chris Wedge was set to direct the proposed film."); 13 are real false alarms, mostly years and dates marked as `DATE_OF_BIRTH` or `ZIPCODE` (e.g. "it was active between 1857 and 1866").

### Size and speed

| Model | Parameters | CPU texts/s | GPU texts/s | License |
|---|---|---|---|---|
| **This model** | **71M** | **49.3** | **331** | **MIT** |
| [OpenMed PII Small](https://huggingface.co/OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1) | 141M | 32.1 | 242 | Apache-2.0 |
| [Piiranha-v1](https://huggingface.co/iiiorg/piiranha-v1-detect-personal-information) | 278M | 12.7 | 116 | CC BY-NC-ND 4.0 |
| [OpenMed PII Large](https://huggingface.co/OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1) | 434M | 4.7 | 39 | Apache-2.0 |

Speed: the same texts for every model, batches of 32, up to 512 tokens, fp32; CPU with 8 threads (300 texts), one GPU (1,000 texts). Parameters include embeddings.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-size-speed-dark.svg">
    <img alt="Size: this model 71M parameters, OpenMed PII Small 141M, Piiranha-v1 278M, OpenMed PII Large 434M. CPU speed: 49.3, 32.1, 12.7 and 4.7 texts per second." src="assets/chart-size-speed-light.svg" width="100%">
  </picture>
</p>


---

## Use in production

Recommended setup: **this model for context-dependent data** (names, addresses, emails, usernames, passwords, secrets, IPs) **plus deterministic patterns for structured numbers** that have a checksum or fixed format (payment cards with the Luhn check, IBANs). A miss by either side is then covered by the other. [Presidio](https://github.com/microsoft/presidio)'s pattern recognizers can play the same role as the regexes below.

[`examples/hybrid_redact.py`](examples/hybrid_redact.py) merges the model's spans with pattern matches:

```bash
python examples/hybrid_redact.py
```

```text
Refund to card [CREDIT_CARD] for [NAME], account [ACCOUNT_NUMBER].
Ticket from user [USERNAME] ([IP_ADDRESS]): my API key [SECRET] stopped working.
```

**With Presidio.** [`examples/presidio_recognizer.py`](examples/presidio_recognizer.py) plugs the model into [Presidio](https://github.com/microsoft/presidio) as a custom recognizer next to Presidio's own pattern recognizers. It needs no spaCy model download (Presidio's `NoOpNlpEngine`, `presidio-analyzer>=2.2.366`). Real output:

```text
CREDIT_CARD     '4111-1111-1111-1111'            1.00  CreditCardRecognizer
PERSON          'Jane Roe'                       1.00  PIIDetector
IBAN_CODE       'GB82 WEST 1234 5698 7654 32'    1.00  IbanRecognizer
ACCOUNT_NUMBER  'GB82 WEST 1234 5698 7654 32'    1.00  PIIDetector
USERNAME        'jroe_test'                      1.00  PIIDetector
IP_ADDRESS      '10.0.0.12'                      1.00  PIIDetector
SECRET          'api_key=FAKEKEY0000000000abcd'  1.00  PIIDetector
MEDICAL_LICENSE 'EY0000000'                      1.00  MedicalLicenseRecognizer
```

The last line is Presidio's own pattern firing inside the fake key; disable recognizers you do not need with `analyzer.registry.remove_recognizer(...)`. Use `presidio-anonymizer` on these results to mask the text.

For texts longer than 512 tokens keep `stride=128` in the pipeline (as in the examples). Review the output before using it for legal or compliance redaction.

## Test on your own data

Redact a CSV and see what was found, per type ([`examples/sample.csv`](examples/sample.csv) has three made-up rows; use `--column` for your own column name):

```bash
python examples/redact_csv.py examples/sample.csv --column text
```

```text
3 rows -> examples/sample_redacted.csv
  NAME            2
  PHONE           1
  EMAIL           1
  DATE_OF_BIRTH   1
  SSN             1
  USERNAME        1
  PASSWORD        1
```

To measure precision, recall and F1 on texts you have labeled, save them as JSON lines, one `{"text": ..., "spans": [[start, end, "TYPE"], ...]}` per line with the 17 type names above, and run:

```bash
python evaluate.py --sets my_set.jsonl
python evaluate.py --sets my_set.jsonl --model iiiorg/piiranha-v1-detect-personal-information   # compare
```

## Reproduce in one command

```bash
pip install -r requirements.txt && python evaluate.py
```

[`evaluate.py`](evaluate.py) downloads the model and the four public test sets from Hugging Face, takes the same fixed parts as in the tables and prints, for each set (this is the v1.0.1 CPU float32 run with the pinned `requirements.txt`; the tables above came from a GPU bfloat16 run and agree to within 0.001):

```text
test set                                        texts   spans  hidden  full    PII-P   PII-R   PII-F1  type-F1
NVIDIA Nemotron-PII, test                        5000   22739  0.992   0.992   0.993   0.995   0.994   0.983
Gretel PII masking EN v1, test                   5000   19053  0.994   0.994   0.993   0.996   0.995   0.971
Gretel synthetic PII finance, test (EN)          1481    4982  0.920   0.916   0.940   0.940   0.940   0.907
ai4privacy pii-masking-400k, validation (EN)     5000    5864  0.827   0.824   0.625   0.855   0.722   0.623
```

False positives on clean text: `python false_positives.py` (prints the 157 / 3,896 result above).

The same script scores other models on the same parts:

```bash
python evaluate.py --model iiiorg/piiranha-v1-detect-personal-information
python evaluate.py --model OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1
python evaluate.py --shared        # only the 15 types Piiranha-v1 also has
```

On a GPU the full run takes minutes; on a CPU, an hour or more (the run above took about 87 minutes on a shared, busy CPU machine). The held-out business test is not public, so it is not part of this run.

## Requirements

| | |
|---|---|
| Python | 3.9+ |
| Libraries | `transformers>=4.56`, `torch`, `sentencepiece` (`datasets`, `numpy` for `evaluate.py`); exact tested versions in [`requirements.txt`](requirements.txt) (Python 3.14, PyTorch 2.15.0, Transformers 5.27.1) |
| Weights | 283 MB, `model.safetensors` (fp32); loading does not run pickled code |
| SHA-256 of weights | `4cf73959ced9f8a983202271a22cd7c8d1b77954fc90986082771d9ff8bf4491` |
| CPU | 49.3 texts/s with 8 threads (batches of 32, up to 512 tokens, fp32) |
| GPU | 331 texts/s on one GPU, same settings |
| Context | 512 tokens per window; longer texts with a sliding window (`stride`) |

## Data and licenses

| Data | Use | Split | License |
|---|---|---|---|
| [nvidia/Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) | training | train | CC BY 4.0 |
| [gretelai/gretel-pii-masking-en-v1](https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1) | training | train | Apache-2.0 |
| [gretelai/synthetic_pii_finance_multilingual](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual) | training | train, English only | Apache-2.0 |
| Synthetic English business texts written for this model with a language model | training | 3,997 texts | not published |
| [ai4privacy/pii-masking-400k](https://huggingface.co/datasets/ai4privacy/pii-masking-400k) | evaluation only (its license does not allow training) | validation, English | see dataset |
| Base model [microsoft/deberta-v3-xsmall](https://huggingface.co/microsoft/deberta-v3-xsmall) | starting weights | — | MIT |

Test splits of all datasets were used only for the final evaluation, once. **Code and weights of this model: MIT.** The training recipe is not published.

## Model details

- Architecture: DeBERTa-v3 (`microsoft/deberta-v3-xsmall`, MIT), 12 layers, hidden size 384, 70.7M parameters including embeddings, with a token-classification head.
- Labels: `O` plus 17 types: `NAME` `EMAIL` `PHONE` `STREET_ADDRESS` `CITY` `ZIPCODE` `DATE_OF_BIRTH` `SSN` `TAX_ID` `ID_NUMBER` `DRIVER_LICENSE` `CREDIT_CARD` `ACCOUNT_NUMBER` `USERNAME` `PASSWORD` `IP_ADDRESS` `SECRET`. One label per token (no B-/I- prefixes); `aggregation_strategy="simple"` joins neighboring tokens of the same type into one span.
- Language: English.
- Frameworks: PyTorch, Hugging Face Transformers (safetensors weights).

---

## Performance by PII type

Character-level F1 of this model per type (— means the type is not labeled in that test set):

| Type | Nemotron-PII | Gretel PII EN | Gretel PII finance | ai4privacy | New held-out test |
|---|---|---|---|---|---|
| NAME | 0.994 | 0.992 | 0.921 | 0.807 | 0.998 |
| EMAIL | 0.998 | 0.998 | 0.972 | 0.987 | 1.000 |
| PHONE | 0.997 | 0.997 | 0.946 | 0.796 | 1.000 |
| STREET_ADDRESS | 0.995 | 0.996 | 0.944 | 0.579 | 0.999 |
| CITY | 0.952 | 0.931 | — | 0.746 | 0.998 |
| ZIPCODE | 0.973 | 0.956 | — | 0.496 | 1.000 |
| DATE_OF_BIRTH | 0.984 | 0.976 | 0.923 | 0.589 | 0.987 |
| SSN | 0.943 | 0.993 | 0.952 | 0.588 | 0.984 |
| TAX_ID | 0.976 | 0.762 | — | 0.637 | 0.988 |
| ID_NUMBER | 0.989 | 0.998 | 0.899 | 0.161 | 0.993 |
| DRIVER_LICENSE | — | — | 0.910 | 0.513 | 0.993 |
| CREDIT_CARD | 0.998 | 0.991 | 0.824 | 0.471 | 0.992 |
| ACCOUNT_NUMBER | 0.991 | 0.982 | 0.926 | 0.440 | 0.997 |
| USERNAME | 0.984 | 0.994 | 0.808 | 0.832 | 1.000 |
| PASSWORD | 0.968 | 0.990 | 0.913 | 0.708 | 1.000 |
| IP_ADDRESS | 0.999 | 0.998 | 0.871 | — | 0.980 |
| SECRET | 0.994 | 0.989 | 0.896 | — | 0.988 |

On ai4privacy most spans are found (0.827 hidden) but often get a different type than that dataset uses, which is why its per-type scores are lower.

## Support and versions

- Current version: **1.0.1** (2026-12-14; documentation and tooling, weights unchanged). Changes are listed in [CHANGELOG.md](CHANGELOG.md); the weights' SHA-256 is in [Requirements](#requirements).
- Found personal data the model missed, or a false positive? Use the issue forms: [missed PII](https://github.com/arsentev-ai/piiranha-alternative-detect-personal-information/issues/new?template=missed_pii.yml), [false positive](https://github.com/arsentev-ai/piiranha-alternative-detect-personal-information/issues/new?template=false_positive.yml). Use made-up data only.
- Security problems in the code or published files: see [SECURITY.md](SECURITY.md). Contributions: [CONTRIBUTING.md](CONTRIBUTING.md).

## Limitations

- **English only.**
- **Weak types on ai4privacy** (character F1): `ID_NUMBER` 0.161, `ACCOUNT_NUMBER` 0.440, `CREDIT_CARD` 0.471, `ZIPCODE` 0.496, `DRIVER_LICENSE` 0.513, `STREET_ADDRESS` 0.579. On the other test sets (in-domain for this model) the same types score 0.82–1.00. For card, account and ID numbers add patterns, with checksums where the format has one ([Use in production](#use-in-production)).
- **No type for states, countries or organizations.** In "Springfield, IL 62704" the state code stays visible; in "Acme Corp, 1 Infinite Loop, Cupertino, California, USA" only the street and the city are masked.
- **Known misses** (real outputs of v1.0.1): in "Please contact John Doe at john.doe@example.com" neither the name nor the email is masked (only the `.` and `@` get marked); in "Example: Joe Bloggs, 123 Main Street, Anytown." the name is masked but the address and town are not. "Jane Doe", "John Smith", "Max Mustermann" and "Richard Roe" are masked.
- **In-domain advantage:** on Nemotron-PII and the Gretel sets this model saw the training splits; the held-out business test shares a generator family with part of the training texts. The cleanest comparison is ai4privacy.
- **Not a compliance guarantee.** Detection is statistical: it misses some spans and marks some extra text. Do not use it as the only safeguard for legal or compliance redaction; review the output and keep other controls. This model does not by itself make a dataset anonymous.
- Independent model, not affiliated with or endorsed by the authors of Piiranha-v1 or OpenMed. They are named here only to describe what this model can replace and how it compares.

## Independent results — send yours

No independent reproductions have been reported yet. If you run `evaluate.py`, `false_positives.py` or test the model on your own data, please file an [independent reproduction / eval report](https://github.com/arsentev-ai/piiranha-alternative-detect-personal-information/issues/new?template=benchmark_result.yml), including results that disagree with ours. Reports will be linked here.

## Citation

```bibtex
@misc{arsentev_pii_detector_2026,
  title={PII Detector: an open MIT-licensed alternative to Piiranha-v1 for detecting personal information},
  author={Arsentev, Evgenii},
  year={2026},
  version={1.0.1},
  howpublished={\url{https://huggingface.co/arsentev-ai/piiranha-alternative-detect-personal-information}},
  doi={10.5281/zenodo.25155040}
}
```

DOI: [10.5281/zenodo.25155040](https://doi.org/10.5281/zenodo.25155040)

## Author

[Evgenii Arsentev](https://arsentev.ai) ([ORCID](https://orcid.org/0000-0002-9120-7298), [Wikidata](https://www.wikidata.org/wiki/Q141398931), [Hugging Face](https://huggingface.co/arsentev-ai)). Questions and bug reports: open an issue in this repository.

## License

[MIT](LICENSE) for both the **model weights** and the **code**: commercial and non-commercial use, modification and redistribution are allowed. The same MIT license is declared on the [Hugging Face model card](https://huggingface.co/arsentev-ai/piiranha-alternative-detect-personal-information). The base model `microsoft/deberta-v3-xsmall` is MIT as well.

The model is provided "as is", without warranty of any kind. You are responsible for making sure your use of the model and of its outputs complies with the laws that apply to you.
