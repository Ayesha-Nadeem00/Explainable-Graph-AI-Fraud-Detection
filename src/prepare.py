"""Create the fixed splits and the planted-ring files. Run once per dataset:

    python -m src.prepare elliptic
    python -m src.prepare amazon
"""
import argparse

from .data import PROCESSED_DIR, RESULTS_DIR, ROOT, load_amazon, load_elliptic, save_graph
from .rings import RingConfig, inject_rings, ring_report, save_rings
from .splits import (
    check_split,
    random_split,
    save_split,
    split_summary,
    temporal_split,
)

CONFIG_DIR = ROOT / "configs"


def _plant_rings(g, dataset: str, train_by_seed: dict, seeds) -> None:
    cfg = RingConfig.from_json(CONFIG_DIR / f"rings_{dataset}.json")
    for seed in seeds:
        g_rings, rings = inject_rings(g, cfg, seed=seed, profile_idx=train_by_seed[seed])
        save_rings(RESULTS_DIR / "rings" / f"{dataset}_rings_seed{seed}.json", rings, cfg, seed)
        if seed == seeds[0]:
            save_graph(g_rings, PROCESSED_DIR / f"{dataset}_rings.npz")
            print(f"\nRing graph (seed {seed}): {g_rings.num_nodes} nodes, {g_rings.num_edges} edges")
            print(ring_report(g_rings, rings).describe().round(2))


def prepare_elliptic(seeds) -> None:
    g = load_elliptic()
    temporal = temporal_split(g)
    check_split(g, temporal)
    save_split(temporal, RESULTS_DIR / "splits" / "elliptic_temporal.npz")
    print("Temporal split\n", split_summary(g, temporal))
    for seed in seeds:
        rnd = random_split(g, seed, like=temporal)
        check_split(g, rnd)
        save_split(rnd, RESULTS_DIR / "splits" / f"elliptic_random_seed{seed}.npz")
        print(f"\nRandom split, seed {seed}\n", split_summary(g, rnd))
    _plant_rings(g, "elliptic", {seed: temporal["train"] for seed in seeds}, seeds)


def prepare_amazon(seeds) -> None:
    g = load_amazon()
    train_by_seed = {}
    for seed in seeds:
        sp = random_split(g, seed)
        check_split(g, sp)
        save_split(sp, RESULTS_DIR / "splits" / f"amazon_random_seed{seed}.npz")
        train_by_seed[seed] = sp["train"]
        print(f"\nRandom split, seed {seed}\n", split_summary(g, sp))
    _plant_rings(g, "amazon", train_by_seed, seeds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["elliptic", "amazon"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    {"elliptic": prepare_elliptic, "amazon": prepare_amazon}[args.dataset](args.seeds)


if __name__ == "__main__":
    main()
