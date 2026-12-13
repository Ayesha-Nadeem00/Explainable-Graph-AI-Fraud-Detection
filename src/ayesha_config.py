"""Settings that depend on Zainab's file-name tokens. Run `python src/inspect_preds.py` to see the
tokens that really exist in results/preds, then edit the sets below if they differ."""
# noise token meaning "graph not perturbed"
NO_NOISE = {"none", "clean", "noise0", "nonoise", "orig", "original", "base", "0"}
# imbalance token used for the MAIN results (other tokens are compared in the imbalance table)
MAIN_IMBALANCE = "class_weight"
# model names that are GNNs
GNN_MODELS = {"gcn", "sage", "graphsage"}
# feature-set tokens that mean "neighbourhood-aggregated features"
AGG_FEATURES = {"localagg", "allagg"}
# the realistic (leakage-aware) split of each dataset
REALISTIC_SPLIT = {"elliptic": "temporal", "amazon": "temporal"}   # if missing, "temporal" is used
# (first, second) split pair used for H1
PAIRS = {"random": "temporal", "transductive": "inductive"}
