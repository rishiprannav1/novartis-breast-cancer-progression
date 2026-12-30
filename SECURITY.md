# Data Governance & Security Policy

This repository models clinical survival outcomes under strict data-privacy and reproducibility practices:

- **No Patient Data:** Zero raw competition datasets, patient-level rows, identifiers (`USUBJID`), or submission predictions are stored in Git history.
- **Aggregate Reporting Only:** All documentation and charts contain strictly aggregate statistics (bin counts, cross-validation scores, standardized coefficient summaries).
- **No Secrets:** Credentials (`kaggle.json`, `.env`, tokens, private keys) are blocked via `.gitignore` and verified by automated CI checks on every push.
- **Offline Reproducibility:** Submission notebooks run completely offline with zero outbound network calls.

If you ever spot an accidental data leak or sensitive file, please open a private report directly with the repository owner.
