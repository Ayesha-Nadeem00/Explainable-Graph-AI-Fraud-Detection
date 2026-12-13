"""Streamlit app. Reads ONLY app/artifacts/ (precomputed, no raw data, no torch)."""
import json, sys
from pathlib import Path
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from viz_app import subgraph_figure          # networkx + plotly only

ART = HERE / "artifacts"
MARGIN = 0.10                            # "low confidence" band around the threshold
DISCLAIMER = ("Results are **evidence for human review**, not a verdict about any person. False flags can harm "
              "legitimate users. **Planted rings are synthetic** (a controlled proxy, not real fraud).")

st.set_page_config(page_title="Graph Fraud Evidence", layout="wide")
st.title("Explainable Graph AI for Coordinated Fraud Detection")
st.caption(DISCLAIMER)


@st.cache_data
def read_csv(p): return pd.read_csv(p)


@st.cache_data
def read_json(p): return json.load(open(p))


meta = read_json(ART / "meta.json") if (ART / "meta.json").exists() else {"ring_thr": 0.5, "thresholds": {}}
tab1, tab2 = st.tabs(["Investigate", "Experiments"])

with tab1:
    mode = st.radio("Look at", ["Planted ring (synthetic)", "Real dataset node"], horizontal=True)
    if mode == "Planted ring (synthetic)":
        files = sorted((ART / "explanations").glob("*_examples.json"))
        if not files:
            st.info("No precomputed ring explanations yet.")
        else:
            f = st.selectbox("Explanation set", files, format_func=lambda p: p.stem.replace("_examples", ""))
            exs = read_json(f)
            raw = st.text_input("Ring-node id to inspect (leave empty to browse by number)", "")
            ex = None
            if raw.strip():
                if not raw.strip().lstrip("-").isdigit():
                    st.error("Please enter a whole number (a node id).")
                else:
                    match = [e for e in exs if e["target"] == int(raw)]
                    st.error(f"Node {raw} was not explained offline. Available ids: {[e['target'] for e in exs][:10]} ...") if not match else None
                    ex = match[0] if match else None
            else:
                ex = exs[int(st.number_input("Example number", 1, max(len(exs), 1), 1)) - 1] if exs else None
            if ex:
                thr = meta["ring_thr"]; left, right = st.columns([1, 2])
                left.metric("Fraud score of explained node", f"{ex['score']:.2f}", delta=f"threshold {thr:.2f}", delta_color="off")
                if abs(ex["score"] - thr) < MARGIN:
                    left.warning("Low confidence: the score is close to the threshold. Review manually.")
                left.metric(f"Ring-member recall@{ex['k']}", f"{ex['recall']:.2f}")
                left.write("True ring: " + ", ".join(map(str, ex["ring"])))
                left.write("Explainer top-k: " + ", ".join(map(str, ex["topk"])))
                right.plotly_chart(subgraph_figure(ex), width="stretch")
    else:
        dsets = sorted(p.stem for p in (ART / "preds").glob("*.csv")) if (ART / "preds").exists() else []
        if not dsets:
            st.info("No prediction artifacts yet.")
        else:
            ds = st.selectbox("Dataset", dsets); df = read_csv(ART / "preds" / f"{ds}.csv")
            thr = meta["thresholds"].get(ds, 0.5)
            raw = st.text_input("Node id")
            if not raw.strip():
                st.info("Enter a node id to see its fraud score.")
            elif not raw.strip().isdigit():
                st.error("Node id must be a whole number.")
            else:
                row = df[df.node_id == int(raw)]
                if row.empty:
                    st.error(f"Node {raw} is not in the test set of {ds}. Example ids: {df.node_id.head(5).tolist()}")
                else:
                    r = row.iloc[0]; s = float(r.y_score)
                    st.metric("Fraud score", f"{s:.3f}", delta=f"threshold {thr:.3f}", delta_color="off")
                    step_txt = "n/a (this dataset has no time steps)" if pd.isna(r.time_step) else int(r.time_step)
                    st.write("Time step:", step_txt, "| prediction:", "**FRAUD**" if s >= thr else "**legitimate**")
                    if abs(s - thr) < MARGIN:
                        st.warning("Low confidence: the score is close to the threshold. Review manually.")

with tab2:
    names = {"h1_gap": "H1: random vs temporal / transductive vs inductive", "model_comparison": "Model comparison",
             "h2_check": "H2: GNN vs RF + aggregated features", "per_step_f1": "Per-time-step F1",
             "degree_bins": "F1 by degree bucket", "noise": "Graph noise", "imbalance": "Class-weight vs resampling",
             "aggregation_ablation": "Neighbourhood aggregation on/off", "explanations": "Explanation scores (planted rings)"}
    for key, title in names.items():
        p = ART / "tables" / f"{key}.csv"; st.subheader(title)
        st.dataframe(read_csv(p), width="stretch") if p.exists() else st.caption("Not available yet.")
    for fig in sorted((ART / "figures").glob("*.png")) if (ART / "figures").exists() else []:
        st.image(str(fig), caption=fig.stem)
st.divider(); st.caption(DISCLAIMER)
st.caption("Data: Elliptic Data Set (Weber et al., 2019; CC BY-NC-ND 4.0) and the Amazon fraud graph (GADBench version). "
           "No raw data or per-transaction records of the Elliptic data set are published here: only aggregate results and "
           "anonymised synthetic ring examples. Coursework project, non-commercial.")
