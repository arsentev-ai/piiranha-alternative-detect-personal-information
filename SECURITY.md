# Security policy

PII Detector is an open MIT-licensed model that marks personal data in English text. The weights are on Hugging Face (arsentev-ai/piiranha-alternative-detect-personal-information) in safetensors format, so loading them does not run pickled code.

The model can miss personal data and can mark text that is not personal data. Do not rely on it as the only safeguard for legal or compliance redaction: review the output, and keep other controls in place. Text written on purpose to hide personal data from a detector (unusual spelling, split numbers, encodings) may get through.

To report a security problem in the code or the published files, use GitHub private vulnerability reporting on this repository. For missed or wrong spans and other ordinary bugs, please open a normal issue.
