Explainable Graph AI for Coordinated Fraud Detection

When does graph structure help, and can the evidence be trusted?

CS-451 Artificial Intelligence, Final Semester Project (Track A, R&D) International Islamic University, Islamabad. Instructor: Dr. Ahmad Mustafa

Live app: https://explainable-graph-ai-fraud-detection-yzw3udjmc628svh4ebcshg.streamlit.app/

What this project is about

Fraudulent accounts often work together, so the fraud can show up in the connections between accounts and not in any single record. Graph neural networks (GNNs) are popular for this, and explanation tools can point at a small subgraph as "the evidence" for a flagged node.

Earlier work gives reasons to be careful. Some benchmarks found that a Random Forest with simple neighbour features can match or beat GNNs. So instead of assuming graphs help, we ran a controlled study and asked three questions:

How much do evaluation choices (random vs temporal split, graph noise, class imbalance handling) change the conclusion?
Does a GNN really beat a strong tabular baseline?
When we plant fraud rings with known members, do GNN explanations actually find them?

Because the public datasets label single nodes and not groups, we study coordination using planted synthetic rings (5 to 10 nodes, dense internal links, fraud-like features, camouflage links to normal nodes). We know exactly who is in each ring, so we can score the explanations against the truth.

Team
Member	Role
Zainab Hanif Chaudhary (team lead)	Data, graph construction, ring injection, tabular models, MLP, GCN, GraphSAGE, imbalance and noise experiments
Ayesha Nadeem	Evaluation, explanation scoring, error analysis, Streamlit app, deployment, documentation
Datasets
Dataset	Description	Source	Licence
Elliptic Bitcoin transactions	About 200k transactions, 166 features, 49 time steps, pseudonymous public blockchain data	Kaggle release	CC BY-NC-ND 4.0
Amazon fraud graph (GADBench version)	About 11.9k reviewer nodes, 25 features, feature-only graph	GADBench	See data/README.md

No personal data is collected or used. Raw datasets are not stored in this repository. They are downloaded by script. Because Elliptic is licensed NoDerivatives, the deployed app does not ship per-node Elliptic predictions. Full source and licence notes are in data/README.md.

Method in short
Models: Logistic Regression, Random Forest, Random Forest with neighbour-aggregated features, MLP, GCN, GraphSAGE.
Splits: Elliptic temporal split with training on steps 1 to 34, validation on 35 to 41 and test on 42 to 49, compared with a random split. Amazon uses random splits.
Seeds: 0, 1 and 2 for every experiment, reported as mean and spread.
Metrics: fraud-class F1 and PR-AUC (accuracy is misleading at 2% to 15% fraud), recall at fixed precision, per-time-step F1, with bootstrap confidence intervals. The decision threshold is chosen on validation data only.
Experiments: random vs temporal gap, GNN vs Random Forest, class weighting vs resampling, edge noise (removal, addition, shuffled edges), neighbour aggregation ablation.
Explanations: GNNExplainer on planted rings, compared with a random-subgraph baseline and a highest-degree-neighbour baseline. Scored with recall and precision at k, Jaccard stability, fidelity and sparsity.
Error analysis: misclassified nodes and poorly explained rings, grouped by cause.
The app

The Streamlit app loads precomputed results, so it starts fast and does not need PyTorch Geometric.

Investigate: pick a dataset and a node (or a planted ring), see the fraud score, the evidence subgraph and a short feature table. A low-confidence warning appears when the score is close to the threshold.
Experiments: results tables, seed spread, split comparison, noise and imbalance experiments, and explanation scores.
Run the app locally
bash
git clone https://github.com/Ayesha-Nadeem00/Explainable-Graph-AI-Fraud-Detection.git
cd Explainable-Graph-AI-Fraud-Detection
pip install -r app/requirements.txt
streamlit run app/app.py
Reproduce the experiments

The full pipeline needs more libraries (PyTorch, PyTorch Geometric, TensorFlow/Keras, scikit-learn, networkx) than the app. Install them in a virtual environment first.

bash
python -m src.download_data amazon          # Elliptic needs Kaggle credentials
python -m src.prepare amazon                # splits and planted rings
python -m src.gnn amazon --archs gcn sage --rings --features all --seeds 0 1 2
python -m src.run_explanations --dataset amazon --arch gcn --features all --seeds 0 1 2
python src/make_tables.py --n_boot 50       # evaluation tables and figures
python src/build_artifacts.py --best amazon_random_rf_all_none_class_weight
python src/error_analysis.py --stem amazon_random_rf_all_none_class_weight

Explanation runs are slow on CPU, so we ran them on Google Colab with a limited sample of nodes.

Repository layout
app/        Streamlit app and its light requirements.txt
src/        data, models, metrics, tables, explanations, error analysis
configs/    ring generation settings
results/    tables, figures and prediction files
models/     trained checkpoints for the ring experiments
data/       data notes and licences (raw data is not committed)
notebooks/  EDA and Colab notebooks
Responsible use and limitations
This tool gives evidence for human review. It is not a verdict about any person. A false flag can harm a legitimate user, so a person must always check the result.
The planted rings are synthetic. They are a controlled proxy for coordinated fraud, not real fraud, and results on them may not carry over to real rings.
Elliptic labels are partial (many nodes are unlabelled), and the datasets do not describe accounts inside one single system.
GNN explainers are slow, so explanations were computed for a sample of nodes and not for the whole graph.
A study that finds no GNN advantage, or weak explanations, is still a valid result. We report what we measured and nothing else.
Licence and data terms

Code in this repository is for coursework. Dataset terms are recorded in data/README.md. Please follow each dataset's own licence if you reuse any of the data.