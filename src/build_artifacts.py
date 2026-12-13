"""Copies ONLY small precomputed files into app/artifacts/ (no raw data, no features, no train rows).
  python src/build_artifacts.py --best elliptic_temporal_gcn_graph_none_class_weight amazon_inductive_gcn_graph_none_class_weight
--best = file name WITHOUT '_seed0.csv.gz' (seed 0 is used). Use `python src/inspect_preds.py` to see names."""
import argparse, json, shutil
from pathlib import Path
from io_utils import load_pred_file, threshold_for, parse_name

ROOT = Path(__file__).resolve().parents[1]; ART = ROOT / "app/artifacts"


def anonymize(ex: dict) -> dict:
    """Replace every real node id by 0,1,2,... (0 = explained node, then ring members, then others), so the public
    app never exposes ids of the original data set. Only structure + importance are kept."""
    ring, nodes = [int(n) for n in ex["ring"]], [int(n) for n in ex["nodes"]]
    order = [int(ex["target"])] + [n for n in ring if n != ex["target"]] + [n for n in nodes if n not in ring and n != ex["target"]]
    order += [int(n) for n in ex["topk"] if int(n) not in order]
    m = {n: i for i, n in enumerate(dict.fromkeys(order))}
    out = dict(ex)
    out.update(target=m[int(ex["target"])], ring=[m[n] for n in ring], topk=[m[int(n)] for n in ex["topk"]],
               nodes=sorted(m[n] for n in nodes if n in m),
               edges=[[m[int(u)], m[int(v)]] for u, v in ex["edges"] if int(u) in m and int(v) in m],
               importance={str(m[int(k)]): v for k, v in ex["importance"].items() if int(k) in m})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ring_thr", type=float, default=0.5)
    ap.add_argument("--best", nargs="*", default=[])
    ap.add_argument("--allow-elliptic-nodes", action="store_true",
                    help="publish per-node Elliptic scores (CC BY-NC-ND data: leave OFF unless the licence question is settled)")
    a = ap.parse_args()
    for sub in ["tables", "figures", "explanations", "preds"]:
        (ART / sub).mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "results/tables").glob("*.csv"):
        if f.name != "all_runs.csv": shutil.copy(f, ART / "tables" / f.name)      # all_runs has file paths: not needed
    for f in (ROOT / "results/figures").glob("*.png"): shutil.copy(f, ART / "figures" / f.name)
    for f in (ROOT / "results/explanations").glob("*_examples.json"):
        json.dump([anonymize(e) for e in json.load(open(f))], open(ART / "explanations" / f.name, "w"))
    meta = {"ring_thr": a.ring_thr, "thresholds": {}}
    for stem_ in a.best:
        p = ROOT / "results/preds" / f"{stem_}_seed0.csv.gz"
        if not p.exists():
            print(f"NOT FOUND: {p.name}"); continue
        ds = parse_name(p.name)["dataset"]
        if ds == "elliptic" and not a.allow_elliptic_nodes:
            print(f"SKIPPED {p.name}: per-node Elliptic scores are not published (CC BY-NC-ND). Use --allow-elliptic-nodes to override.")
            continue
        df = load_pred_file(p); thr, _ = threshold_for(p, df)
        df[df.subset == "test"][["node_id", "time_step", "y_true", "y_score"]].to_csv(ART / "preds" / f"{ds}.csv", index=False)
        meta["thresholds"][ds] = thr
    json.dump(meta, open(ART / "meta.json", "w"), indent=1); print("artifacts ready:", meta)


if __name__ == "__main__":
    main()
