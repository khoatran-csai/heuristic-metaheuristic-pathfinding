"""Generate 300-DPI benchmark plots from actual saved runs."""
import argparse
import inspect
import json
from pathlib import Path
from experiment_common import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_benchmarks(out,raw=None):
    out = Path(out)
    restore_output(out)
    raw = pd.read_csv(out/"benchmark_raw.csv") if raw is None else raw
    figdir = out/"figures"
    figdir.mkdir(exist_ok=True)
    for family,group in raw.groupby("map_family"):
        for metric in ("cost","runtime_ms"):
            fig,ax = plt.subplots(figsize=(8,4))
            groups = [(a,g[metric].dropna().to_numpy()) for a,g in group.groupby("algorithm") if g[metric].notna().any()]
            if groups:
                label_key = "tick_labels" if "tick_labels" in inspect.signature(ax.boxplot).parameters else "labels"
                ax.boxplot([v for _,v in groups],**{label_key:[a for a,_ in groups]})
            population = "successful runs only; instance mix may differ" if metric == "cost" else "all attempted runs"
            ax.set(ylabel=metric,title=f"{family}: {population}")
            fig.tight_layout()
            fig.savefig(figdir/f"{family}_{metric}_boxplot.png",dpi=300)
            plt.close(fig)
    fig,ax = plt.subplots(figsize=(7,4))
    for algorithm,group in raw[raw.algorithm.isin(["ACO","Hybrid"])].groupby("algorithm"):
        histories = [np.asarray(json.loads(s),float) for s in group.convergence_history.dropna() if s != "[]"]
        if histories:
            matrix = np.array(histories)
            matrix[~np.isfinite(matrix)] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",RuntimeWarning)
                med = np.nanmedian(matrix,axis=0)
            ax.plot(np.arange(1,len(med)+1),med,label=algorithm)
    ax.set(xlabel="Iteration",ylabel="Median incumbent cost (successful incumbents)",title="Convergence; failures excluded at each iteration")
    if ax.lines:
        ax.legend()
    fig.tight_layout()
    fig.savefig(figdir/"convergence.png",dpi=300)
    plt.close(fig)
    instances = json.loads((out/"scenario_split.json").read_text())
    for family in raw.map_family.unique():
        successful = raw[(raw.map_family == family) & raw.success]
        if successful.empty:
            continue
        algorithm_count = raw[raw.map_family == family].algorithm.nunique()
        coverage = successful.groupby("instance_id").algorithm.nunique()
        eligible = coverage[coverage == algorithm_count].index
        if len(eligible) == 0:
            eligible = coverage[coverage == coverage.max()].index
        baselines = successful[(successful.algorithm == "A*") & successful.instance_id.isin(eligible)]
        target = successful[successful.algorithm == "A*"].cost.median()
        identity = baselines.loc[(baselines.cost-target).abs().idxmin(),"instance_id"] if not baselines.empty else eligible[0]
        instance = next(x for x in instances if x["instance_id"] == identity)
        fig,ax = plt.subplots(figsize=(7,7))
        ax.imshow(np.load(instance["grid_file"]),cmap="Greys",origin="upper")
        all_points = []
        for algorithm,group in raw[(raw.instance_id == identity) & raw.success].groupby("algorithm"):
            group = group.sort_values("cost")
            path = np.array(json.loads(group.iloc[len(group)//2].path))
            all_points.extend(path)
            ax.plot(path[:,1],path[:,0],label=algorithm,linewidth=1.5)
        points = np.asarray(all_points)
        ax.scatter(instance["start"][1],instance["start"][0],marker="o",color="green",label="Start",zorder=5)
        ax.scatter(instance["goal"][1],instance["goal"][0],marker="*",color="black",label="Goal",zorder=5)
        ax.set_xlim(points[:,1].min()-3,points[:,1].max()+3)
        ax.set_ylim(points[:,0].max()+3,points[:,0].min()-3)
        ax.legend()
        ax.set(title=identity+"\nMedian successful path per algorithm",xlabel="Column",ylabel="Row")
        fig.tight_layout()
        fig.savefig(figdir/f"{family}_paths.png",dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",default="output")
    args = p.parse_args()
    plot_benchmarks(args.out)
    compact_output(args.out)

