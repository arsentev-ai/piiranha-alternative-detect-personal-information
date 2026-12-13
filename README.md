<p align="center">
  <img alt="PII Detector by Evgenii Arsentev: open MIT alternative to Piiranha-v1 for detecting and redacting personal information" src="assets/banner.png" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/arsentev-ai/piiranha-alternative-detect-personal-information"><img alt="Model on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-piiranha--alternative--detect--personal--information-d6ac54?labelColor=16203a"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-d6ac54?labelColor=16203a"></a>
  <img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-d6ac54?labelColor=16203a&logo=python&logoColor=white">
  <img alt="Transformers token-classification" src="https://img.shields.io/badge/%F0%9F%A4%97%20transformers-token--classification-d6ac54?labelColor=16203a">
  <img alt="71M parameters" src="https://img.shields.io/badge/size-71M%20params-d6ac54?labelColor=16203a">
  <a href="https://doi.org/10.5281/zenodo.25155040"><img alt="DOI 10.5281/zenodo.25155040" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25155040-d6ac54?labelColor=16203a"></a>
</p>

# PII Detector — open MIT alternative to Piiranha-v1

**PII Detector finds and hides personal information in English text: a free, MIT-licensed alternative to [Piiranha-v1](https://huggingface.co/iiiorg/piiranha-v1-detect-personal-information) that is 4× smaller, 3.9× faster on CPU and hides more personal data on four of five test sets.**

It is a token-classification model (DeBERTa-v3, 71M parameters) that marks 17 types of personal data — names, emails, phone numbers, street addresses, cities, ZIP codes, dates of birth, SSNs, tax IDs, ID and passport numbers, driver's licenses, credit cards, account numbers, usernames, passwords, IP addresses and secrets such as API keys — so you can redact text before it goes to logs, analytics, a third-party API or a language model. Piiranha-v1 is licensed CC BY-NC-ND 4.0 (no commercial use); this model is MIT, free for commercial use.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-hidden-dark.svg">
    <img alt="Share of personal data hidden on five test sets. This model: 0.992, 0.994, 0.919, 0.827, 0.995. OpenMed PII Small: 0.984, 0.888, 0.715, 0.825, 0.962. Piiranha-v1: 0.662, 0.531, 0.385, 0.947, 0.537." src="assets/chart-hidden-light.svg" width="100%">
  </picture>
</p>

---

## At a glance

| | |
|---|---|
| **Task** | Token classification: detect and redact personal data (PII) |
| **Types** | 17: `NAME` `EMAIL` `PHONE` `STREET_ADDRESS` `CITY` `ZIPCODE` `DATE_OF_BIRTH` `SSN` `TAX_ID` `ID_NUMBER` `DRIVER_LICENSE` `CREDIT_CARD` `ACCOUNT_NUMBER` `USERNAME` `PASSWORD` `IP_ADDRESS` `SECRET` |
| **Language** | English |
| **Size** | 71M parameters (DeBERTa-v3-xsmall, 12 layers, hidden size 384) |
| **Speed** | 49.3 texts/s on CPU (8 threads), 331 texts/s on GPU |
| **Context** | 512 tokens per window; longer texts are handled with a sliding window (`stride`) |
| **License** | MIT — commercial use allowed |
| **Works with** | 🤗 Transformers `pipeline("token-classification")`, PyTorch, safetensors |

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

## Examples

Real outputs of the model (all people, numbers and addresses below are made up):

| Input | Redacted by the model |
|---|---|
| Dear Mr. Daniel Sample, your new card 4111 1111 1111 1111 has been sent to 12 Fake Street, Springfield, IL 62704. | Dear [NAME], your new card [CREDIT_CARD] has been sent to [STREET_ADDRESS], [CITY], IL [ZIPCODE]. |
| Customer: Jane Roe. Date of birth: 01/02/1980. SSN: 123-45-6789. Username: jroe_test. Password: Hunter2!pass. | Customer: [NAME]. Date of birth: [DATE_OF_BIRTH]. SSN: [SSN]. Username: [USERNAME]. Password: [PASSWORD]. |
| Driver license D123-4567-8901 and passport X00000000 belong to Tom Example, 55 Sample Road, Testville 99999. | Driver license [DRIVER_LICENSE] and passport [ID_NUMBER] belong to [NAME], [STREET_ADDRESS], [CITY] [ZIPCODE]. |

---

## Comparison with other open PII models

Share of personal-data spans hidden (higher is better):

| Model | Params | CPU texts/s | GPU texts/s | Nemotron-PII | Gretel EN | Gretel finance | ai4privacy | Held-out test | License |
|---|---|---|---|---|---|---|---|---|---|
| **This model** | **71M** | **49.3** | **331** | **0.992** | **0.994**† | **0.919**† | 0.827 | **0.995** | **MIT** |
| [OpenMed PII Small](https://huggingface.co/OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1) | 141M | 32.1 | 242 | 0.984\* | 0.888 | 0.715 | 0.825 | 0.962 | Apache-2.0 |
| [OpenMed PII Large](https://huggingface.co/OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1) | 434M | 4.7 | 39 | 0.979\* | 0.869 | 0.677 | 0.771 | 0.941 | Apache-2.0 |
| [Piiranha-v1](https://huggingface.co/iiiorg/piiranha-v1-detect-personal-information) | 278M | 12.7 | 116 | 0.662 | 0.531 | 0.385 | **0.947**\* | 0.537 | CC BY-NC-ND 4.0 |

\* That model was trained on this dataset, so the score is not a held-out result for it. † This model saw the training split of this dataset (never its test split); the other models did not, so part of the gap comes from data, not only from the model.

A span counts as hidden when at least 90% of its non-space characters are marked as personal data of any type. Test sets: NVIDIA Nemotron-PII test (5,000 texts), Gretel PII masking EN v1 test (5,000), Gretel synthetic PII finance test, English (1,481), ai4privacy pii-masking-400k validation, English (5,000), and a new held-out test of 725 English business texts (see Limitations). Speed: the same texts for every model, batches of 32, up to 512 tokens, fp32; CPU with 8 threads (300 texts), one GPU (1,000 texts). Parameters include embeddings.

<details>
<summary><b>Two more metrics: character-level PII F1 and type accuracy</b></summary>

Character-level F1 of "personal data or not" (counts over-masking as well as misses):

| Model | Nemotron-PII | Gretel PII EN | Gretel PII finance | ai4privacy | New held-out test |
|---|---|---|---|---|---|
| **This model** | **0.994** | **0.995** | **0.941** | 0.723 | **0.997** |
| OpenMed PII Small | 0.986 | 0.946 | 0.796 | 0.675 | 0.980 |
| OpenMed PII Large | 0.987 | 0.940 | 0.826 | 0.666 | 0.976 |
| Piiranha-v1 | 0.724 | 0.740 | 0.676 | **0.955** | 0.751 |

Type accuracy: character-level F1 per type, averaged over the types present in the test set (macro-F1):

| Model | Nemotron-PII | Gretel PII EN | Gretel PII finance | ai4privacy | New held-out test |
|---|---|---|---|---|---|
| **This model** | **0.983** | **0.971** | **0.907** | 0.623 | **0.994** |
| OpenMed PII Small | 0.963 | 0.764 | 0.523 | 0.536 | 0.875 |
| OpenMed PII Large | 0.966 | 0.773 | 0.621 | 0.553 | 0.866 |
| Piiranha-v1 | 0.616 | 0.466 | 0.477 | **0.898** | 0.587 |

Piiranha-v1 has no `IP_ADDRESS` and `SECRET` types. Scores on the 15 types it shares with this model are in [`results.json`](results.json) (`shared_15_types`); they do not change the picture.

</details>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-size-speed-dark.svg">
    <img alt="Size: this model 71M parameters, OpenMed PII Small 141M, Piiranha-v1 278M, OpenMed PII Large 434M. CPU speed: 49.3, 32.1, 12.7 and 4.7 texts per second." src="assets/chart-size-speed-light.svg" width="100%">
  </picture>
</p>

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

---

## Limitations

- **English only** for now.
- **ai4privacy is the cleanest outside test** (neither this model nor OpenMed was trained on it). There the share of hidden spans is a tie with OpenMed PII Small (0.827 vs 0.825); this model over-masks less (PII F1 0.72 vs 0.68) and names the type more accurately (0.62 vs 0.54). Piiranha-v1 is best there (0.947) because that dataset is its own training data.
- **Gretel sets:** this model saw their training splits and OpenMed did not, so part of the lead there comes from data, not only from the model.
- **The new held-out test** was written by the same generator family as part of the training texts. No text overlaps (0 exact and 0 near-duplicate matches), but part of the lead there may come from that. This test set is not published.
- **No type for states, countries or organizations.** In "Springfield, IL 62704" the state code stays visible.
- **Well-known placeholder names** such as "John Doe", and emails built from them, may be left unmasked; real-looking names are masked.
- Detection is statistical: it misses some spans and marks some extra text. For legal or compliance redaction, review the output; this model does not by itself make a dataset anonymous.
- Independent model, not affiliated with or endorsed by the authors of Piiranha-v1 or OpenMed. They are named here only to describe what this model can replace and how it compares.

## Reproduce the table

```bash
pip install "transformers>=4.56" torch datasets sentencepiece numpy
# this model, downloaded from Hugging Face
python evaluate.py
# other models on the same test sets
python evaluate.py --model iiiorg/piiranha-v1-detect-personal-information
python evaluate.py --model OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1
# only the 15 types Piiranha-v1 also has
python evaluate.py --shared
```

[`evaluate.py`](evaluate.py) downloads the four public test sets, takes the same fixed parts as in the table, runs the model with 512-token windows and prints the share of hidden spans, PII F1 and type macro-F1 for each set. On a GPU the full run takes minutes; on a CPU, an hour or more. The table was scored on a GPU with bfloat16; a CPU run in float32 gives the same numbers to within 0.001 (for example Gretel PII finance 0.920 instead of 0.919, ai4privacy PII F1 0.722 instead of 0.723). The raw numbers for every model we compared, including per-type F1, are in [`results.json`](results.json). The new held-out test is not public; you can score any set of your own in the same format with `python evaluate.py --sets my_set.jsonl` (one `{"text": ..., "spans": [[start, end, "TYPE"], ...]}` per line).

## Model details

- Architecture: DeBERTa-v3 (`microsoft/deberta-v3-xsmall`, MIT), 12 layers, hidden size 384, 70.7M parameters including embeddings, with a token-classification head.
- Labels: `O` plus the 17 types above, one label per token (no B-/I- prefixes); `aggregation_strategy="simple"` joins neighboring tokens of the same type into one span.
- Training data: open-licensed data only.
- Language: English.
- Frameworks: PyTorch, Hugging Face Transformers (safetensors weights). Tested with Transformers 5.26 and PyTorch 2.15.

## Citation

```bibtex
@misc{arsentev_pii_detector_2026,
  title={PII Detector: an open MIT-licensed alternative to Piiranha-v1 for detecting personal information},
  author={Arsentev, Evgenii},
  year={2026},
  howpublished={\url{https://huggingface.co/arsentev-ai/piiranha-alternative-detect-personal-information}},
  doi={10.5281/zenodo.25155040}
}
```

DOI: [10.5281/zenodo.25155040](https://doi.org/10.5281/zenodo.25155040)

## Author

[Evgenii Arsentev](https://arsentev.ai) ([ORCID](https://orcid.org/0000-0002-9120-7298), [Wikidata](https://www.wikidata.org/wiki/Q141398931), [Hugging Face](https://huggingface.co/arsentev-ai)). Questions and bug reports: open an issue in this repository.

## License

[MIT](LICENSE): the model weights and the code. Commercial and non-commercial use, modification and redistribution are allowed. The base model `microsoft/deberta-v3-xsmall` is MIT as well.

The model is provided "as is", without warranty of any kind. You are responsible for making sure your use of the model and of its outputs complies with the laws that apply to you.
