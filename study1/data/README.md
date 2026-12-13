# Data

Raw data are not redistributed. Download them from the original public sources and run the preparation scripts.

| Dataset | Source | File(s) needed |
|---|---|---|
| PaySim | Kaggle: "Synthetic Financial Datasets For Fraud Detection" (https://www.kaggle.com/datasets/ealaxi/paysim1) | `PS_20174392719_1491204439457_log.csv` |
| AMLworld HI-Small, LI-Small | Kaggle: "IBM Transactions for Anti Money Laundering (AML)" (https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml); see also https://github.com/IBM/AML-Data | `HI-Small_Trans.csv`, `LI-Small_Trans.csv` |
| Elliptic | Kaggle: "Elliptic Data Set" (https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) | folder `elliptic_bitcoin_dataset/` |

```
python prep_tx.py paysim /path/to/PS_20174392719_1491204439457_log.csv
python prep_tx.py hi     /path/to/HI-Small_Trans.csv
python prep_tx.py li     /path/to/LI-Small_Trans.csv
python prep_elliptic.py  /path/to/elliptic_bitcoin_dataset
```

Each call writes `data/<name>/` (transactions or node features, `mule_round` ground truth used only by the
simulator's oracle and by evaluation, and `meta.json` with round length and development/test split).
