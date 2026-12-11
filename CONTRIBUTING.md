# Contributing to PII Detector

Issues and pull requests are welcome. The most useful contributions are examples the model gets wrong: the text, the spans the model returned, the spans you expect, and a short reason. **Use made-up data only** (names like Jane Roe, 555 phone numbers, example.com emails, test card numbers): never paste real personal data into an issue. Please don't send texts from the evaluation sets (NVIDIA Nemotron-PII, Gretel PII, ai4privacy) as training examples.

For code changes, run `python evaluate.py` before and after the change and paste both outputs in the pull request. Contributions are accepted under the MIT License of the repository.
