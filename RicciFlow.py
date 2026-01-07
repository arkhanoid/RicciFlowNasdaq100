import sys
import math
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

# -----------------------------
# 0) Optional: install missing packages (comment out if you prefer manual installs)
# -----------------------------
def _pip_install(pkg: str):
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

try:
    import yfinance as yf
except Exception:
    _pip_install("yfinance")
    import yfinance as yf

try:
    from GraphRicciCurvature.OllivierRicci import OllivierRicci
except Exception:
    _pip_install("GraphRicciCurvature")
    from GraphRicciCurvature.OllivierRicci import OllivierRicci


# -----------------------------
# 1) Get NASDAQ-100 tickers
#    (Wikipedia is the simplest public source)
# -----------------------------
def get_nasdaq100_tickers() -> list[str]:
    url = "https://en.wikipedia.org/wiki/Nasdaq-100"
    # Add a User-Agent header to mimic a browser and avoid 403 Forbidden errors
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"}
    tables = pd.read_html(url, storage_options={'User-Agent': headers['User-Agent']})
    # Usually the constituents table has a column like "Ticker" or "Symbol"
    # We'll search for the first table that contains such a column.
    tickers = None
    for t in tables:
        cols = [c.lower() for c in t.columns.astype(str)]
        if any("ticker" in c or "symbol" in c for c in cols):
            # heuristically pick that column
            col = None
            for c in t.columns:
                cl = str(c).lower()
                if "ticker" in cl or "symbol" in cl:
                    col = c
                    break
            tickers = t[col].astype(str).str.strip().tolist()
            break

    if not tickers:
        raise RuntimeError("Could not parse NASDAQ-100 tickers from Wikipedia. Try updating the parser.")

    # yfinance uses "-" instead of "." for some tickers (e.g., BRK.B -> BRK-B)
    tickers = [x.replace(".", "-") for x in tickers]

    # Some pages include notes; keep only plausible tickers
    tickers = [x for x in tickers if 1 <= len(x) <= 10 and x.isascii()]
    tickers = sorted(list(dict.fromkeys(tickers)))
    return tickers


# -----------------------------
# 2) Download last year of daily adjusted close data
# -----------------------------
def download_prices(tickers: list[str], period="1y", interval="1d") -> pd.DataFrame:
    df = yf.download(
        tickers=tickers,
        period=period,
        interval=interval,
        auto_adjust=True,
        group_by="column",
        threads=True,
        progress=False
    )
    # yfinance returns different shapes depending on tickers count
    # We want a DataFrame with columns=tickers
    if isinstance(df.columns, pd.MultiIndex):
        # auto_adjust=True -> "Close" exists (often)
        # Prefer "Close" if present, else take first level.
        lvl0 = df.columns.get_level_values(0).astype(str)
        if "Close" in set(lvl0):
            prices = df["Close"].copy()
        else:
            # fallback: take the first field
            first_field = df.columns.levels[0][0]
            prices = df[first_field].copy()
    else:
        # single ticker case
        prices = df.rename(columns={"Close": tickers[0]}) if "Close" in df.columns else df.copy()

    # drop columns with too many NaNs
    prices = prices.dropna(axis=1, thresh=int(0.9 * len(prices)))
    # forward-fill remaining small gaps, then drop any still-missing rows
    prices = prices.ffill().dropna(axis=0, how="any")
    return prices


# -----------------------------
# 3) Build correlation-distance matrix and complete graph
# -----------------------------
def corr_distance(prices: pd.DataFrame) -> pd.DataFrame:
    returns = np.log(prices).diff().dropna()
    corr = returns.corr().clip(-1, 1)
    dist = np.sqrt(2.0 * (1.0 - corr))
    # numerical cleanup
    dist.values[np.diag_indices_from(dist.values)] = 0.0
    return dist


def build_complete_graph(dist: pd.DataFrame) -> nx.Graph:
    nodes = dist.columns.tolist()
    G = nx.Graph()
    G.add_nodes_from(nodes)
    # Add edges with distance weight. For curvature code, we store as "weight".
    A = dist.values
    n = len(nodes)
    for i in range(n):
        for j in range(i + 1, n):
            w = float(A[i, j])
            if np.isfinite(w) and w > 0:
                G.add_edge(nodes[i], nodes[j], weight=w)
    return G


# -----------------------------
# 4) Ricci flow iteration (simple discrete update)
# -----------------------------
def compute_orc_curvature(G: nx.Graph, alpha=0.5, verbose="ERROR") -> dict[tuple[str, str], float]:
    """
    Uses GraphRicciCurvature's OllivierRicci to compute kappa on edges.
    Returns dict keyed by (u,v) with u < v in sorted order.
    """
    orc = OllivierRicci(G, alpha=alpha, verbose=verbose)
    orc.compute_ricci_curvature()
    kappa = {}
    for u, v, data in orc.G.edges(data=True):
        ku = float(data.get("ricciCurvature", np.nan))
        if not np.isfinite(ku):
            continue
        a, b = (u, v) if str(u) <= str(v) else (v, u)
        kappa[(a, b)] = ku
    return kappa


def ricci_flow(
    G0: nx.Graph,
    iterations=8,
    alpha=0.5,
    clamp_kappa=(-2.0, 2.0),
    min_weight=1e-6,
    rescale_mean=True,
    verbose="ERROR"
) -> tuple[nx.Graph, list[dict]]:
    """
    Iterates:
      w_ij <- (1 - kappa_ij) * w_ij
    with clamps to stabilize dense graphs.
    Returns final graph and history list with snapshots of stats.
    """
    G = G0.copy()

    def mean_w(Gx):
        ws = [d["weight"] for *_, d in Gx.edges(data=True)]
        return float(np.mean(ws)) if ws else 1.0

    target_mean = mean_w(G)
    history = []

    for it in range(iterations):
        kappa = compute_orc_curvature(G, alpha=alpha, verbose=verbose)

        # update weights
        new_weights = {}
        for u, v, data in G.edges(data=True):
            a, b = (u, v) if str(u) <= str(v) else (v, u)
            w = float(data["weight"])
            k = float(kappa.get((a, b), 0.0))
            k = max(clamp_kappa[0], min(clamp_kappa[1], k))
            w_new = (1.0 - k) * w
            if not np.isfinite(w_new):
                w_new = w
            w_new = max(min_weight, w_new)
            new_weights[(u, v)] = w_new

        # apply
        for (u, v), w_new in new_weights.items():
            G[u][v]["weight"] = w_new

        # optional: keep global scale comparable
        if rescale_mean:
            m = mean_w(G)
            if m > 0:
                scale = target_mean / m
                for u, v, data in G.edges(data=True):
                    data["weight"] = max(min_weight, float(data["weight"]) * scale)

        # record
        curvs = np.array(list(kappa.values()), dtype=float)
        ws = np.array([d["weight"] for *_, d in G.edges(data=True)], dtype=float)
        history.append({
            "iter": it,
            "kappa_mean": float(np.nanmean(curvs)) if len(curvs) else np.nan,
            "kappa_std": float(np.nanstd(curvs)) if len(curvs) else np.nan,
            "w_mean": float(np.mean(ws)) if len(ws) else np.nan,
            "w_std": float(np.std(ws)) if len(ws) else np.nan,
            "kappa_sample": curvs  # for hist plots if needed
        })

        print(f"[iter {it+1:02d}/{iterations}] "
              f"kappa mean={history[-1]['kappa_mean']:.4f}, std={history[-1]['kappa_std']:.4f} | "
              f"w mean={history[-1]['w_mean']:.4f}, std={history[-1]['w_std']:.4f}")

    return G, history


# -----------------------------
# 5) Plot helpers
# -----------------------------
def plot_heatmap(dist: pd.DataFrame, title: str):
    plt.figure(figsize=(10, 8))
    plt.imshow(dist.values, aspect="auto")
    plt.colorbar(label="distance")
    plt.title(title)
    plt.xlabel("stocks")
    plt.ylabel("stocks")
    plt.tight_layout()
    plt.show()


def graph_to_distance_df(G: nx.Graph, nodes: list[str]) -> pd.DataFrame:
    n = len(nodes)
    A = np.zeros((n, n), dtype=float)
    idx = {nodes[i]: i for i in range(n)}
    for u, v, data in G.edges(data=True):
        i, j = idx[u], idx[v]
        w = float(data["weight"])
        A[i, j] = w
        A[j, i] = w
    return pd.DataFrame(A, index=nodes, columns=nodes)


def plot_mst(G: nx.Graph, title: str, seed=7):
    # Minimum spanning tree based on distance weights
    T = nx.minimum_spanning_tree(G, weight="weight")
    # For layout, use spring with "distance" as weight -> invert so closer = stronger attraction
    # But spring_layout expects "weight" as strength, not distance.
    # We'll add an attribute invw.
    H = T.copy()
    for u, v, d in H.edges(data=True):
        d["invw"] = 1.0 / max(1e-6, d["weight"])

    pos = nx.spring_layout(H, seed=seed, weight="invw", k=None, iterations=200)

    plt.figure(figsize=(12, 9))
    nx.draw_networkx_nodes(H, pos, node_size=120, alpha=0.9)
    nx.draw_networkx_edges(H, pos, width=1.2, alpha=0.6)
    nx.draw_networkx_labels(H, pos, font_size=7)

    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def plot_curvature_hist(curv0: np.ndarray, curv1: np.ndarray, title: str):
    plt.figure(figsize=(10, 6))
    plt.hist(curv0[np.isfinite(curv0)], bins=40, alpha=0.6, label="initial")
    plt.hist(curv1[np.isfinite(curv1)], bins=40, alpha=0.6, label="final")
    plt.title(title)
    plt.xlabel("Ollivier-Ricci curvature (edge)")
    plt.ylabel("count")
    plt.legend()
    plt.tight_layout()
    plt.show()


# -----------------------------
# 6) Run everything
# -----------------------------
if __name__ == "__main__":
    # Parameters you may tune:
    PERIOD = "1y"
    INTERVAL = "1d"
    RF_ITERS = 8          # dense graphs can get unstable if you push too far
    ORC_ALPHA = 0.5       # 0.5 is common; try 0.3–0.8
    CLAMP_KAPPA = (-2.0, 2.0)

    print("Fetching NASDAQ-100 tickers...")
    tickers = get_nasdaq100_tickers()
    print(f"Tickers found: {len(tickers)}")

    print("Downloading prices (yfinance)...")
    prices = download_prices(tickers, period=PERIOD, interval=INTERVAL)
    tickers_used = prices.columns.tolist()
    print(f"Tickers with sufficient data: {len(tickers_used)} | Date range: {prices.index.min()} -> {prices.index.max()}")

    print("Building correlation-distance matrix...")
    dist0 = corr_distance(prices)

    print("Building complete graph...")
    G0 = build_complete_graph(dist0)

    # Initial curvature snapshot (for histogram)
    print("Computing initial curvature (for reference)...")
    k0 = compute_orc_curvature(G0, alpha=ORC_ALPHA, verbose="ERROR")
    curv0 = np.array(list(k0.values()), dtype=float)

    print("Running Ricci-flow iterations...")
    Gf, hist = ricci_flow(
        G0,
        iterations=RF_ITERS,
        alpha=ORC_ALPHA,
        clamp_kappa=CLAMP_KAPPA,
        rescale_mean=True,
        verbose="ERROR"
    )

    print("Computing final curvature (for reference)...")
    k1 = compute_orc_curvature(Gf, alpha=ORC_ALPHA, verbose="ERROR")
    curv1 = np.array(list(k1.values()), dtype=float)

    # Convert final graph to distance matrix (same node order)
    distf = graph_to_distance_df(Gf, tickers_used)

    # -----------------------------
    # Plots
    # -----------------------------
    plot_heatmap(dist0.loc[tickers_used, tickers_used], "NASDAQ-100 correlation distance (initial)")
    plot_heatmap(distf.loc[tickers_used, tickers_used], "NASDAQ-100 distance after Ricci-flow (final)")

    plot_mst(G0, "Minimum Spanning Tree (initial distances)")
    plot_mst(Gf, "Minimum Spanning Tree (final distances after Ricci-flow)")

    plot_curvature_hist(curv0, curv1, "Edge curvature distribution: initial vs final")

    # Optional: print iteration stats table
    stats = pd.DataFrame([{k: v for k, v in d.items() if k != "kappa_sample"} for d in hist])
    print("\nIteration stats:")
    print(stats.to_string(index=False))
