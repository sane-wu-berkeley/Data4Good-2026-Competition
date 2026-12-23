# Kaggle verification form: drafted answers (check before submitting)

- Registered team name: [TEAM NAME]  (also rename the ZIP to [TEAM NAME]_Code.zip)
- Registered email: [REGISTERED EMAIL]
- Matching Kaggle submission: the selected Kaggle upload. The final local candidate `submission.csv` has SHA-256 `04dbd162a16f1e19fa88141744f340f02ec78f96ab7c6305e9461cc6834aa355`. Confirm the selected CSV and record its submission ID or time and public score after uploading.
- External data used? No. The model uses only train.csv and test.csv from the Kaggle competition.
- Were known answers (withheld test labels) accessed or used? No. Test Priority labels were never viewed or used; the 2025 test file has no Priority column and predictions come only from the model trained on 2022-2024 labels.
  Each teammate should confirm this for their own earlier work before the form goes in; if anyone is unsure, the form allows "Unsure" with an explanation.
- Reproduction: two full local runs of the refined model produced byte-identical CSVs and validation reports. `verify_match.py` reports 0 of 134,462 predictions differ. Confirm against the selected Kaggle CSV before filing.
