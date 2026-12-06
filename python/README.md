# netfilter: Python port

A Python port of the MATLAB code in this repository. It covers MST and PMFG network filtering, DBHT clustering on a PMFG or TMFG, QIS and EWMA correlation estimation, market-mode removal, rolling-window analysis, bootstrap reliability and network metrics.

## Install

```bash
cd python
pip install -r requirements.txt
```

It needs Python 3.9 or later, with numpy, scipy, networkx, pandas and matplotlib. Two packages are optional: `planarity` makes the PMFG about 20 times faster, and `tqdm` gives progress bars. No MATLAB toolboxes or compiled MatlabBGL files are needed.

## Quick start

```python
import netfilter as nf

data = nf.load_data()                     # reads ../Data/Data.mat
pmfg = nf.get_filtered_network(data["rets"], None, data["names"], "PMFG",
                               standardise=True, remove_market_mode=True,
                               dist_method="QIS_correlDistMetric", plot=True)
clusters = nf.get_clusters(data["rets"], None, data["names"],
                           "QIS_correlDistMetric", "DBHT_PMFG",
                           max_clusters=15, comp_partition=data["all_sector_num"])
print(clusters["tables"]["clusterIDsOrdered"])
```

Alternatively, run one of the scripts, which mirror the MATLAB `Scripts/` folder. Each script has its inputs at the top:

| MATLAB script | Python script |
|---|---|
| `scr_RunCorrelAnalysis.m` | `scripts/run_correl_analysis.py` |
| `scr_RunNetworkFilter.m` | `scripts/run_network_filter.py` |
| `scr_RunNetworkFilter_Dynamic.m` | `scripts/run_network_filter_dynamic.py` |
| `scr_RunClustering.m` | `scripts/run_clustering.py` |
| `scr_RunClustering_Dynamic.m` | `scripts/run_clustering_dynamic.py` |
| `scr_RunBootstrapNetwork.m` | `scripts/run_bootstrap_network.py` |
| `scr_RunBootstrapDBHT.m` | `scripts/run_bootstrap_dbht.py` |
| *(new)* multiplex analysis | `scripts/run_multiplex.py` |
| *(new)* rolling multiplex | `scripts/run_multiplex_dynamic.py` |

```bash
python scripts/run_clustering.py
```

Unlike the MATLAB scripts, these can be run from any folder.

## Function map

| MATLAB | Python (`netfilter.`) |
|---|---|
| `EWMA_Wts` | `ewma_weights` |
| `covMatWtd` | `cov_weighted` |
| `QIS_Wtd` | `qis_weighted` |
| `preProcessRets` | `preprocess_returns` |
| `correlToDistMetric` | `corr_to_dist` |
| `corrcov` | `cov_to_corr` |
| `minspantree` | `mst` |
| `pmfg` (External Functions) | `pmfg` |
| `PMFG_T2s` (inside `DBHTs.m`) | `tmfg` |
| `getFilteredNetwork` / `_Dynamic` | `get_filtered_network` / `get_filtered_network_dynamic` |
| `networkMetrics` | `network_metrics` |
| `DBHTs` | `dbht` |
| `getClusters` / `_Dynamic` | `get_clusters` / `get_clusters_dynamic` |
| `RandIndex` | `adjusted_rand_index` |
| `correlationAnalysis` / `_Dynamic` | `correlation_analysis` / `correlation_analysis_dynamic` |
| `bootstrapNetwork` | `bootstrap_network` |
| `bootstrapDBHT` | `bootstrap_dbht` |
| `adj2pajek2` | `to_pajek` |
| *(new)* | `build_multiplex`, `Layer`, `multiplex_analysis`, `multiplex.*` |

Results come back as dictionaries with the same field names as the MATLAB output structs. For example, `out["metrics"]["node"]["hybrid"]["XpY"]` matches `stOut.metrics.node.Hybrid.XpY`, and `out["tables"]["ARI"]` is a pandas DataFrame.

## Multiplex analysis

`netfilter.multiplex` builds a **multiplex network**: several networks (layers) on the same assets. It then analyses the layers together, following the template in [ngozzi/multiplex](https://github.com/ngozzi/multiplex) (Battiston, Nicosia & Latora). By default the layers are Pearson, Spearman and Kendall PMFGs, but each layer can be almost anything.

The approach is inspired by *The multiplex dependency structure of financial markets*, N. Musumeci, V. Nicosia, T. Aste, T. Di Matteo, V. Latora (2016), https://arxiv.org/abs/1606.04872v1. The measures follow Battiston, Nicosia & Latora (2014, 2017); full references are in the [main README](../README.md#references).

```python
import netfilter as nf
from netfilter import Layer

data = nf.load_data()
sectors = dict(zip(data["names"], data["super_sector_names"]))

# default: Pearson, Spearman and Kendall PMFGs
mplex = nf.build_multiplex(data["rets"], None, data["names"])

# or choose your own layers
mplex = nf.build_multiplex(data["rets"], None, data["names"], layers=[
    "pearson",                                                  # built-in measure
    Layer("tail", "lower_tail", params={"q": 0.05}),            # built-in, with a parameter
    Layer("dcor", "distance_correlation", network_filter="MST"),  # its own filter
    Layer("beta", my_function, kind="similarity"),              # f(returns, weights) -> p x p
    Layer("analyst", my_matrix, kind="distance"),               # numpy array or labelled DataFrame
    Layer("supply_chain", my_graph),                            # networkx Graph, used as it is
])
res = nf.multiplex_analysis(mplex["layers"], sectors, plot=True)
```

Or run `python scripts/run_multiplex.py`. It prints the results and saves the tables, figures and layer edge lists to `results/multiplex/`. The script includes a worked example with custom layers (`EXAMPLE_CUSTOM_LAYERS`).

### Layers

Returns are pre-processed once, exactly as in `get_filtered_network` (standardising, market-mode removal and time weights). Each layer is a `Layer(name, source, kind, network_filter, raw_returns, params)`. A plain string is short for a built-in measure.

| `source` | What happens |
|---|---|
| a built-in name | the measure is computed from the processed returns |
| a function `f(returns, weights, **params)` | it gets the processed returns (raw returns if `raw_returns=True`) and must return a p × p matrix |
| a numpy array | a p × p matrix in the order of `names` |
| a pandas DataFrame | a matrix labelled by asset name, in any order |
| a networkx Graph | used as it is: nodes outside `names` are dropped and listed in `inputs["dropped_nodes"]`, and assets missing from the graph become unlinked nodes |

`kind` says how to read a matrix. It is required for functions and matrices; built-ins set it themselves.
- `"correlation"`: values in [-1, 1]. The distance is `sqrt(2(1 - x))` and the similarity `1 + x`.
- `"similarity"`: larger means more strongly linked.
- `"distance"`: smaller means more strongly linked.
- `"adjacency"`: the matrix is already a network, and its non-zero entries are the edges.

`network_filter` is `"PMFG"`, `"MST"` or `None` (no filtering) for each layer. If a layer doesn't set it, it uses the default from `build_multiplex`, and adjacency layers and graphs are never filtered. The MST and PMFG depend only on the order of the values, so a similarity and a distance that rank the pairs in the same order give the same network. A non-symmetric (directed) input keeps the stronger direction of each pair.

**Built-in measures** (`netfilter.multiplex.BUILTIN_MEASURES`). All of them accept time weights.

| Name | Kind | Measure |
|---|---|---|
| `pearson` | correlation | Pearson correlation, QIS-shrunk if `shrinkage=True`. This layer is the same network as `get_filtered_network`'s PMFG. |
| `spearman` | correlation | the same estimator applied to each asset's ranks |
| `kendall` | correlation | Kendall tau-b, with each pair of dates weighted by `w_s · w_t`. It matches `scipy.stats.kendalltau` with equal weights. |
| `partial` | correlation | the partial correlation of each pair given all the other assets, from the (QIS-shrunk) precision matrix |
| `correlation_influence` | similarity | Kenett et al. (2010) correlation influence, the "partial" layer of Musumeci et al. (2016). `d(i\|j)` is the average drop in `i`'s correlations with the other assets once `j` is held fixed, using the Pearson layer's correlations. It is directed; the layer keeps the larger direction of each pair, which gives the same network as Kenett's directed PMFG with no double links. `correlation_influence()` returns the directed matrix and `influence_direction()` gives each link's direction. |
| `distance_correlation` | similarity | distance correlation (Székely et al. 2007). It also picks up non-linear dependence, and it matches the `dcor` package with equal weights. |
| `lower_tail` / `upper_tail` | similarity | how often two assets have their worst (or best) `q` share of days together; `params={"q": 0.1}` by default |

To reproduce the four layers of Musumeci et al. (2016), use `layers=("pearson", "kendall", "lower_tail", "correlation_influence")` with `remove_market_mode=False`. The paper doesn't remove the market mode, and correlation influence mostly measures how much each asset carries the common market factor: once that factor is removed, `d(i|j)` is close to zero and the layer is mostly noise.

**Measures** (`netfilter.multiplex`):

| Function | What it computes |
|---|---|
| `degree_table` | the degree in each layer, plus the overlapping degree `o_i = Σ_a k_i^a` |
| `top_nodes` | the most connected assets per layer and overall |
| `participation_coefficient` | the multiplex participation coefficient: 0 when all of an asset's links are in one layer, 1 when they are spread evenly |
| `cartography` | focused or multiplex × hub or leaf (`isolated` for assets with no links in any layer) |
| `layer_similarity` | the share of assets active in both layers (the template's measure; this is informative for supplied networks that don't link every asset) |
| `edge_overlap` | the Jaccard overlap of edge sets, and how many layers each edge is in |
| `sector_degrees` | the average degree per sector in each layer |
| `write_layers` / `read_layers` | save or load layers as edge lists |

The analysis functions take any `{name: networkx.Graph}` dict, so you can also use them on networks built elsewhere, such as the template's own edge lists.

**Rolling windows.** `build_multiplex_dynamic(rets, dates, w, window, step, names, layers)` builds the multiplex on each rolling window, with the same pre-processing as `build_multiplex`, and tracks per window:
- each asset's degree per layer, overlapping degree and participation coefficient
- the number of distinct links, the mean number of layers per link, the share of links in all layers and in only one, and the Jaccard overlap of each pair of layers

With `dbht_clusters=True` it also clusters every layer with DBHT in each window and returns the adjusted Rand index between layers and, with `comp_partition=`, against a classification such as sectors. `n_jobs=-1` runs the windows in parallel. `scripts/run_multiplex_dynamic.py` runs it and plots the results. On `Data1.mat` (72 stocks, 213 windows of 156 weeks, four layers, with DBHT), it takes about 2 minutes on 4 cores.

**Differences from the template:**
- **Similarity:** PMFG and MST layers contain every asset, so the template's node-activity similarity is always 1. `edge_overlap` is added to compare the layers instead.
- **Hub threshold:** the template used a fixed overlapping degree of 60, which suited its 343-stock data. The default here is the mean plus 2 standard deviations (`z > 2`, as in Battiston et al. 2014), and you can pass any number. With only 20 assets, no stock in `Data.mat` reaches that default, so every stock is classed as a multiplex leaf.
- **Ties in `top_nodes`:** tied assets keep their table order. `tie_break="notebook"` reproduces the template's ordering exactly.

On the template's own data, the package reproduces the notebook's printed top-10 lists, its layer similarities and its cartography counts. `tests/test_multiplex.py` checks this when `MULTIPLEX_TEMPLATE_DATA` points to that repo's `data/` folder.

### Time-scale multiplex

`netfilter.timescale` builds a multiplex whose layers are **time scales**: the same measure and filter (Pearson PMFG by default) applied to returns sampled weekly, monthly, quarterly and so on. The layers then differ only in the sampling frequency, so the multiplex measures show which links persist across horizons.

```python
data = nf.load_data()                                  # weekly returns
R, dates, n_obs = nf.resample_returns(data["rets"], data["dates"], "M")   # monthly

mplex = nf.build_multiplex_timescales(data["rets"], data["dates"], data["names"],
                                      scales=("native", "M", "Q"))       # weekly, monthly, quarterly
res = nf.multiplex_analysis(mplex["layers"], sectors)
mplex["scales"]["monthly"]["n_obs"]                     # native observations in each month
```

- `resample_returns(returns, dates, freq, return_type="simple", input_kind="returns", drop_incomplete=True)` aggregates into non-overlapping calendar periods (`"D"`, `"W"`, `"M"`, `"Q"`, `"Y"`). Simple returns are compounded, `prod(1 + r) - 1`. Log returns (`return_type="log"`) are summed. With `input_kind="prices"`, the last price in each period is used and the return is taken between consecutive period ends. Each period is labelled with its last observed date. Weeks end on Sunday, as in pandas.
- `drop_incomplete=True` drops a first or last period that holds fewer observations than every interior period, such as a month that the data only partly covers.
- The native frequency is inferred from the median gap between dates (`infer_frequency`). Asking for a scale finer than the native one raises an error.
- `measure` is a built-in name or a `Layer`, whose own filter and parameters are used. The other arguments (`standardise`, `remove_market_mode`, `shrinkage`) are passed to `build_multiplex` for every scale.
- `ewma_alpha` is a float or a `{scale: alpha}` dict, keyed by code (`"M"`), name (`"monthly"`) or `"native"`. The decay is per period, so one alpha discounts monthly data much faster in calendar time than weekly data. The default is equal weights.
- Coarser scales have far fewer observations. A warning is raised when a scale has fewer periods than assets (`min_periods`). With 199 weekly returns there are 45 complete months and 14 complete quarters for 20 stocks, so the quarterly layer is mostly noise and QIS shrinkage matters there.

Or run `python scripts/run_multiplex_timescales.py`, which saves tables and figures to `results/multiplex_timescales/`.

## Differences from the MATLAB version

- **Indexing.** Indices are 0-based. DBHT cluster labels (`T8`) are still 1..K. `dbht()` returns the linkage in SciPy format (`Z`) and in the original MATLAB format (`Z_matlab`).
- **DBHT linkage rows.** The rows of the SciPy linkage are sorted by height, as SciPy expects. The tree itself is unchanged.
- **Planarity test.** MATLAB uses MatlabBGL's compiled Boyer–Myrvold test. Python uses the compiled edge-addition test from the `planarity` package when it is installed, and `networkx.check_planarity` (pure Python, about 20 times slower) when it isn't. `pmfg(W, backend=...)` forces one (`"auto"`, `"planarity"` or `"networkx"`). Planarity is a yes/no property, so all of them give the same PMFG. On `Data1.mat` the two Python backends gave identical PMFGs in all 213 rolling windows, and both matched MATLAB's full-sample PMFG edge for edge.
- **Leaf ordering.** `get_clusters` uses SciPy's `optimal_leaf_ordering`, which uses MATLAB's `'adjacent'` criterion rather than `'group'`. This only changes the plotted order and the numbering of the clusters in `clusterIDsOrdered`, not which stocks end up together. The adjusted Rand index is unaffected.
- **Bootstrap seeds.** The bootstrap functions take a `seed` argument so runs can be reproduced. The resamples will differ from MATLAB's `bootstrp`.
- **Bug fixes.** Three MATLAB bugs are fixed in the port:
  - The `(Time Wtd)` plot label was always shown, because `all(w) == 1/n` was always false.
  - For non-correlation distances such as `'euclidean'`, the similarity `S` was computed from a vector rather than a matrix. It is now `1 / (1 + D)`.
  - In `QIS_Wtd`, the effective sample size is rounded down where it is used as an index, so time-weighted QIS also works when there are more assets than effective observations.
- **Ties in centrality ranks.** Values equal to 12 significant figures count as tied. MATLAB's `tiedrank` splits such ties on floating-point noise, so the order it picks is arbitrary. Ties like this are built into the network's shape, for example several leaves on the same hub or mirror-image branches. On the sample MST, stocks 9 and 11 are affected, and their hybrid scores swap by 0.004. On larger networks more stocks are affected (see the second dataset below). The hybrid scores then differ by whole half-rank steps, and the per-window total is unchanged. `matlab_compat` can't reproduce MATLAB's order here (see below).
- **Kernel densities.** MATLAB's `ksdensity` switches to a faster approximation once (data points) × (evaluation points) exceeds 30,000. `ksdensity` here computes the density exactly by default, with the same bandwidth. With 72 assets (2,556 correlations per window) the two differ by about 1e-4. With 190 values they agree to 1e-15. Set `matlab_compat=True` to reproduce MATLAB's method (see *MATLAB compatibility mode* below).
- **Runtime.** The PMFG is the slow part, because it runs a planarity test for each candidate edge. With `planarity` installed, a 72-stock PMFG takes about 0.1 s (2 s with networkx), and a 20-stock one about 1 ms (27 ms). For 72 stocks over 213 rolling windows, the PMFG network and DBHT runs together take about 1 minute, against about 5 in MATLAB and 14 with the networkx test.

### Implementation notes

These choices are needed to match MATLAB exactly. Keep them when changing the code.
- **PageRank.** MATLAB's algorithm is reproduced: start from uniform values and stop when the largest change is at most 1e-4, with at most 100 iterations. A fully converged PageRank differs from MATLAB by about 1.5e-4.
- **PMFG edge order.** Edges are added in MATLAB's column-major `find` order with a stable sort, so ties are broken the same way.
- **DBHT linkage.** DBHT builds merges cluster by cluster, so `matlab_to_scipy_linkage` re-sorts the rows stably by height and relabels them. This is safe because each merge is strictly higher than the merges below it.
- **Distributions.** `ksdensity` uses MATLAB's default bandwidth, and `prctile` maps to numpy's `method="hazen"`.
- **DBHT empty bubbles.** In `BubbleCluster8s`, MATLAB computes `Dpm * (Mdjv * diag(1./counts))` with `Mdjv` sparse. For a converging bubble that has no vertices yet, 1/0 = Inf, but the sparse product skips the zero entries, so that bubble's column is 0 rather than NaN. Unassigned vertices that can reach the bubble are then pulled into it at distance 0. The port reproduces this. Without it, DBHT can return fewer clusters: 8 instead of 10 in one window of the second dataset.
- **Cutting a linkage into k clusters.** `netfilter.clustering.maxclust` follows MATLAB's `cluster(Z, 'maxclust', k)`: it undoes the last k − 1 merges in the order they were made, so it always returns exactly k clusters. SciPy's `fcluster(..., 'maxclust')` cuts at a height and returns fewer when heights tie, which is common at the top of a DBHT tree. For DBHT the cut uses the merges in their original construction order (`Z_matlab`).
- **Multiplex filters.** The MST and PMFG depend only on the order of the values, so layer similarities and distances are shifted to be strictly positive (zeros mean "no edge" in the filter code). For a non-symmetric input, each pair keeps the stronger direction.
- **Multiplex roles.** A node exactly on a threshold counts as hub or multiplex, and `on_boundary` flags it. A node with no links in any layer gets MPC = NaN and the role `isolated`.

## MATLAB compatibility mode

`matlab_compat` reproduces MATLAB's own numerics where they differ from the exact answer. It's off by default. Turn it on for reproducing figures made with the MATLAB code, such as thesis results:

```python
nf.set_matlab_compat(True)                 # globally
with nf.matlab_compat():                   # or for a block
    res = nf.correlation_analysis_dynamic(...)
nf.correlation_analysis(..., matlab_compat=True)   # or per call (overrides the global setting)
```

| What | Default | `matlab_compat=True` |
|---|---|---|
| Kernel density (`ksdensity`, `correlation_analysis`, `correlation_analysis_dynamic`) | Exact Gaussian kernel density | MATLAB's fast method when (data points) × (evaluation points) > 30,000. It sums the kernel over the data within 4 bandwidths of each point, plus the first data point above that window (or the largest point if none is above). Below 30,000 MATLAB is exact too |
| Order of tied centralities in the hybrid score | Ties averaged | Unchanged (see below) |

**How the density method was worked out.** `ksdensity` calls a compiled routine, `matlab.internal.math.univarKDE`, so the method was reverse-engineered by testing against MATLAB R2025b. The switch point is `matlab.internal.math.getBlockSizeForKDE` (30,000). With `matlab_compat`, the port matches MATLAB to about 1e-14:
- on `Data1.mat`: all 213 rolling windows, 41 points each
- on 800 synthetic points: the fast method, the exact method, and points far outside the data

The synthetic reference is in `tests/data/matlab_ksdensity.json`. A future MATLAB release could change the routine.

**Why tie order isn't covered.** MATLAB breaks exact ties on the last-digit noise of its own libraries: Intel MKL for eigenvectors, and its own shortest-path code. Python's noise is different. This was tested on `Data1.mat`: ranking on raw values, as MATLAB's `tiedrank` does, matched MATLAB less often than averaging tied ranks:
- rolling hybrid values differing: 349 with raw ranks, against 266 averaged
- full-sample MST stocks differing: 23 with raw ranks, against 12 averaged
- full-sample PMFG stocks differing: 0 with raw ranks, against 2 averaged

None of five LAPACK eigen-solvers reproduced MATLAB's eigenvector noise. MATLAB's iterative eigenvector solver for networks above 100 nodes converges to the same values (to 1e-17), so it adds no further difference. The differences are confined to genuinely tied centralities, always in whole half-rank steps, and each window's total is unchanged.

## Verification against MATLAB

The port was run side by side with the original MATLAB functions (R2025b) on `Data/Data.mat`. These all match to within about 1e-14:
- the EWMA weights
- the pre-processed returns
- the QIS covariance and correlations
- the MST and PMFG edges
- every weighted centrality, including PageRank
- the hybrid scores (apart from the tie noted above)
- the DBHT clusters and full linkage, on both PMFG and TMFG
- the Ward and average-linkage clusters and merge heights
- the correlation summaries and densities
- every rolling-window output

The MATLAB reference values are saved in `tests/data/`, and `tests/test_matlab_reference.py` checks against them. You can re-run the comparison without MATLAB.

**Second dataset (`Data1.mat`, Dec 2026).** The comparison was repeated on a larger file: 72 JSE stocks, 1,006 weekly returns from Mar 2003 to Jun 2022, and 213 rolling windows. These match MATLAB to within about 1e-13:
- the pre-processed returns
- the 72 × 72 QIS covariance and correlations
- the PMFG (186 edges) and MST
- every weighted and unweighted centrality, including PageRank
- tree lengths
- the DBHT clusters and full linkage, on both PMFG and TMFG
- the Ward and average-linkage clusters
- the correlation summaries
- every rolling-window output: tree length, average similarity, correlation histograms, the DBHT clusters in all 213 windows, and the agreement with the sector classification

The DBHT result only matched in every window after the two DBHT fixes above. The remaining differences are both explained in the notes above. The hybrid scores differ on tied centralities (2 stocks on the full-sample PMFG, 12 on the MST, and 266 of 15,336 rolling values), by whole half-rank steps. The densities differ by about 1e-4, because of MATLAB's approximation. These reference values are not stored in the repo, because the dataset is yours.

## Tests

```bash
cd python
pytest
```

`tests/test_matlab_reference.py` compares against MATLAB. The other tests check the defining properties of each method:
- The weighted covariance matches numpy.
- QIS preserves the trace and is positive definite.
- After market-mode removal, the residuals are orthogonal to the market factor.
- The MST is a tree, and the PMFG and TMFG are planar with 3(N − 2) edges. The PMFG contains the MST.
- Each DBHT linkage is valid and reproduces the DBHT clusters.
- The centralities match networkx.
- The adjusted Rand index matches a hand-worked example.
- Time-scale resampling matches pandas `resample` (compounded simple returns, summed log returns, period-end prices), and the native-scale layer equals a plain one-layer multiplex.

## Possible extensions

- Weighted multiplex measures, such as a strength-based overlapping degree or a weighted participation coefficient.
- A `pyproject.toml` so `netfilter` can be installed with pip. It is currently imported via `sys.path`.
