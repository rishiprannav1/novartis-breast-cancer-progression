# Contributing

Thank you for your interest in this repository! Because this is a research & competition portfolio project focused on clinical survival modeling, please follow these standards for any changes:

1. **Zero Data or Secrets:** Never commit competition CSVs, patient-level records, patient IDs, submission files, trained model binaries, `kaggle.json`, or API tokens.
2. **Clean Notebooks:** Always clear cell outputs and reset `execution_count` to `null` before committing `.ipynb` files.
3. **No Hardcoded Local Paths:** Use `NOVARTIS_DATA_DIR` or relative paths (`data/`) rather than machine-specific paths.
4. **Validation Standard:** Report **10×5 Repeated Stratified CV (`50` folds)** mean, standard deviation, paired ΔC-index, and Wilcoxon p-value against the reference baseline before claiming any improvement.
5. **Run Checks Locally:**
   ```bash
   python3 -m unittest discover -s tests -v
   ```
   All tests and repository hygiene checks must pass in GitHub Actions before merging.
