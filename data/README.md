
# Data

| Dataset | Source | Licence / Terms | Approximate Size | Download |
|---|---|---|---|---|
| Elliptic Bitcoin |  https://www.kaggle.com/datasets/ellipticco/elliptic-data-set |  Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0), https://creativecommons.org/licenses/by-nc-nd/4.0/ | 203,769 nodes, 234,355 edges | `python -m src.download_data elliptic` |
Credit: Elliptic. Paper: Weber et al., "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics", 2019, https://arxiv.org/abs/1908.02591
| Amazon fraud | CARE-GNN repository, `data/Amazon.zip`: https://github.com/YingtongDou/CARE-GNN | Repository licensed under Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0). No separate data licence is stated in the repository. | ~11.9k nodes, ~4.4M edges | `python -m src.download_data amazon` |
Amazon: Dou et al., "Enhancing Graph Neural Network-based Fraud Detectors against Camouflaged Fraudsters", CIKM 2020, https://arxiv.org/abs/2008.08692. The same graph is included in GADBench (Tang et al., NeurIPS 2023).
The raw file is not redistributed in this repository.
Raw datasets are not committed to GitHub.
They will be downloaded locally using the download script.

No personal data is used.


## Elliptic Data Set
Source: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
Licence: CC BY-NC-ND 4.0 (checked on the Kaggle page).
Citation: Weber et al. (2019), "Anti-Money Laundering in Bitcoin: Experimenting with
Graph Convolutional Networks for Financial Forensics", KDD Workshop on Anomaly Detection in Finance.
Use here: non-commercial coursework. The data is downloaded by script and not committed.
Only aggregate results are published; the public app shows no per-transaction records
of this data set, and ring examples use anonymised node ids.