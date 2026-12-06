"""Multiplex across time scales.

Aggregates the returns into non-overlapping periods (weekly, monthly,
quarterly, ...) and builds one network per time scale with the same measure
and filter. The layers then differ only in the sampling frequency, and the
multiplex analysis (overlapping degree, MPC, cartography, edge overlap) shows
which links persist across horizons.

Tables and figures are saved to ``out_dir``.
"""
import _common  # noqa: F401
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import netfilter as nf

data = nf.load_data()

inputs = dict(
    scales=("native", "M", "Q"),         # from 'D', 'W', 'M', 'Q', 'Y'; 'native' = input frequency
    measure="pearson",                   # or a Layer, e.g. Layer("x", "kendall", network_filter="MST")
    network_filter="PMFG",               # {'MST', 'PMFG'}
    standardise=True,
    remove_market_mode=True,
    shrinkage=True,                      # QIS for Pearson and Spearman
    return_type="simple",                # {'simple', 'log'}
    input_kind="returns",                # {'returns', 'prices'}
    ewma_alpha=0.0,                      # float, or {scale: alpha}
    drop_incomplete=True,
    top=10,
    mpc_threshold=0.5,
    overlap_threshold=None,
    plot=True,
    out_dir=Path(__file__).resolve().parents[1] / "results" / "multiplex_timescales",
)

sectors = dict(zip(data["names"], data["super_sector_names"]))
mplex = nf.build_multiplex_timescales(
    data["rets"], data["dates"], data["names"], inputs["scales"], inputs["measure"],
    inputs["network_filter"], inputs["standardise"], inputs["remove_market_mode"],
    inputs["shrinkage"], inputs["return_type"], inputs["input_kind"], inputs["ewma_alpha"],
    inputs["drop_incomplete"])
res = nf.multiplex_analysis(mplex["layers"], sectors, inputs["top"], inputs["mpc_threshold"],
                            inputs["overlap_threshold"], inputs["plot"])

# ------------------------------------------------------------------ report
print(f"Native frequency: {mplex['inputs']['native_freq']}, {len(data['names'])} assets")
for name, sc in mplex["scales"].items():
    print(f"  {name:9s} {len(sc['dates']):4d} periods, "
          f"{sc['dates'][0]:%Y-%m-%d} to {sc['dates'][-1]:%Y-%m-%d}")
print("\n### MOST CONNECTED NODES ###\n", res["top_nodes"].to_string())
carto = res["cartography"]
print("\n### CARTOGRAPHY ###")
print(carto["role"].value_counts().to_string())
print("\n### EDGE OVERLAP (Jaccard) ###\n", res["edge_overlap"]["jaccard"].round(3).to_string())
print("\nEdges by number of scales they appear in:\n",
      res["edge_overlap"]["multiplicity"].to_string())
print("\n### AVERAGE DEGREE BY SECTOR ###\n", res["sector_degrees"].round(2).to_string())

# ------------------------------------------------------------------ save
out = inputs["out_dir"]
(out / "figures").mkdir(parents=True, exist_ok=True)
for name, sc in mplex["scales"].items():
    pd.DataFrame(sc["returns"], index=sc["dates"], columns=data["names"]).to_csv(
        out / f"returns_{name}.csv")
res["degrees"].to_csv(out / "degrees.csv")
carto.to_csv(out / "cartography.csv")
res["edge_overlap"]["jaccard"].to_csv(out / "edge_overlap_jaccard.csv")
res["edge_overlap"]["edge_layers"].to_csv(out / "edge_layers.csv")
res["sector_degrees"].to_csv(out / "sector_degrees.csv")
nf.multiplex.write_layers(mplex["layers"], out / "layers")
for name, fig in res.get("figs", {}).items():
    fig.savefig(out / "figures" / f"{name}.png", dpi=120, bbox_inches="tight")
print(f"\nSaved tables and figures to {out}")
plt.show()
