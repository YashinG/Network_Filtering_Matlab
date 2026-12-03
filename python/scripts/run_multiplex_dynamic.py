"""Multiplex analysis on rolling windows.

Builds the multiplex (by default Pearson, Spearman, Kendall and distance
correlation PMFGs) on each rolling window and tracks how much the layers
agree, which assets are hubs, and how the DBHT clusters of the layers compare
with each other and with the sector classification.
"""
import _common  # noqa: F401
from pathlib import Path

import matplotlib.pyplot as plt

import netfilter as nf


def main():
    data = nf.load_data()

    inputs = dict(
        layers=("pearson", "spearman", "kendall", "distance_correlation"),
        network_filter="PMFG",
        standardise=True,
        remove_market_mode=True,                 # False reproduces Musumeci et al. (2016)
        shrinkage=True,
        ewma_alpha=0.005,                        # {0, 0.005}
        window=52 * 3,                           # 3 years of weekly data
        step=4,                                  # about one month
        dbht_clusters=True,
        n_jobs=-1,                               # all cores
        out_dir=Path(__file__).resolve().parents[1] / "results" / "multiplex_dynamic",
    )

    time_wts, _ = nf.ewma_weights(inputs["window"], inputs["ewma_alpha"])
    res = nf.build_multiplex_dynamic(
        data["rets"], data["dates"], time_wts, inputs["window"], inputs["step"], data["names"],
        inputs["layers"], inputs["network_filter"], inputs["standardise"], inputs["remove_market_mode"],
        inputs["shrinkage"], inputs["dbht_clusters"], data["all_sector_num"], inputs["n_jobs"])

    s = res["summary"]
    print(f"{len(res['dates'])} windows, {res['dates'][0]:%Y-%m-%d} to {res['dates'][-1]:%Y-%m-%d}")
    print(s.describe().round(3).to_string())

    out = inputs["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / "summary.csv")
    res["overlapping"].to_csv(out / "overlapping_degree.csv")
    res["MPC"].to_csv(out / "mpc.csv")

    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax[0].plot(s.index, s["mean_multiplicity"])
    ax[0].set_ylabel("mean layers per link")
    for c in [c for c in s.columns if "|" in c]:
        ax[1].plot(s.index, s[c], label=c)
    ax[1].set_ylabel("Jaccard overlap")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "overlap_over_time.png", dpi=120)

    if inputs["dbht_clusters"]:
        res["ari_layers"].to_csv(out / "dbht_ari_between_layers.csv")
        fig, ax = plt.subplots(figsize=(11, 4))
        for name, df in res["ari_partition"].items():
            ax.plot(df.index, df.iloc[:, -1], label=name)  # last row of all_sector_num: sub-sectors
        ax.set_ylabel("ARI vs sub-sectors")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "dbht_ari_vs_sectors.png", dpi=120)
    plt.show()


if __name__ == "__main__":  # needed for n_jobs != 1 on Windows and macOS
    main()
