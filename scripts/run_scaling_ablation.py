"""Scaling, cProfile and parameter ablation on the tuning split only."""
import argparse
import itertools
from pathlib import Path
from experiment_common import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_ablation(config,out,quick,names):
    guard_dataset(out,"ablation",config,quick)
    target = out/"ablation_results.csv"
    instances = [x for x in discover(config,out,quick,verify_existing=target.exists()) if x["split"] == "tune"]
    runner = Runner(config["timeout_sec"],config.get("worker_startup_timeout_sec",60))
    target = out/"ablation_results.csv"
    done = set()
    if target.exists():
        old = pd.read_csv(target)
        done = set(zip(old.instance_id,old.algorithm,old.params,old.seed))
    repeats = config["quick"]["ablation_runs"] if quick else config["ablation"]["runs"]
    combos = list(itertools.product(*(config["ablation"][key] for key in ("alpha","beta","rho"))))
    if quick:
        combos = [combos[0],combos[-1]]
    try:
        for alpha,beta,rho in combos:
            params = dict(config["aco"],alpha=alpha,beta=beta,rho=rho)
            for instance in instances:
                for algorithm in [a for a in ("ACO","Hybrid") if a in names]:
                    for i in range(repeats):
                        seed = config["seed"]+i
                        if (instance["instance_id"],algorithm,json.dumps(params,sort_keys=True),seed) in done:
                            continue
                        row = run_row(runner,instance,algorithm,params,seed,i,None)
                        row.update(alpha=alpha,beta=beta,rho=rho)
                        append_row(target,row)
            print(f"Ablation alpha={alpha}, beta={beta}, rho={rho}",flush=True)
    finally:
        runner.close()
    if not target.exists():
        return
    frame = pd.read_csv(target)
    frame.to_csv(out/"tuning_results.csv",index=False)
    # Maximize success before minimizing conditional cost. Ties use runtime.
    ranked = frame[frame.algorithm == "ACO"].groupby(["alpha","beta","rho"]).agg(
        success=("success","mean"),cost=("cost","median"),runtime=("runtime_ms","median")).reset_index()
    ranked = ranked.sort_values(["success","cost","runtime"],ascending=[False,True,True],na_position="last")
    if not ranked.empty and ranked.iloc[0].success > 0:
        best = ranked.iloc[0]
        parameters = {k:float(best[k]) for k in ("alpha","beta","rho")}
        (out/"chosen_parameters.json").write_text(json.dumps(dict(parameters=parameters,
            criterion="Tuning success rate descending, then successful median cost, then median runtime.",
            tuning_runs_per_instance=repeats,quick_mode=quick),indent=2),encoding="utf-8")
    figdir = out/"figures"
    figdir.mkdir(exist_ok=True)
    for rho, subset in frame[frame.algorithm == "ACO"].groupby("rho"):
        fig,axes = plt.subplots(1,2,figsize=(10,4))
        for ax,metric in zip(axes,["cost","success"]):
            data = subset.pivot_table(index="alpha",columns="beta",values=metric,aggfunc="median" if metric == "cost" else "mean",dropna=False)
            im = ax.imshow(data.to_numpy(dtype=float),origin="lower",aspect="auto")
            ax.set_xticks(range(len(data.columns)),data.columns)
            ax.set_yticks(range(len(data.index)),data.index)
            ax.set(xlabel="beta",ylabel="alpha",title=f"{metric}, rho={rho}")
            fig.colorbar(im,ax=ax)
        fig.tight_layout()
        fig.savefig(figdir/f"ablation_rho_{rho}.png",dpi=300)
        plt.close(fig)
    fig,ax = plt.subplots(figsize=(6,4))
    rates = frame.groupby("algorithm").success.mean()*100
    ax.bar(rates.index,rates.values)
    ax.set(ylabel="Success (%)",title="Tuning: pure ACO vs nominal Hybrid")
    fig.tight_layout()
    fig.savefig(figdir/"ablation_pure_hybrid.png",dpi=300)
    plt.close(fig)


def run_scaling(config,out,quick,names):
    guard_dataset(out,"scaling",config,quick)
    settings = config["scaling"]
    sizes = settings["sizes"][:2] if quick else settings["sizes"]
    target = out/"scaling_results.csv"
    runner = Runner(config["timeout_sec"],config.get("worker_startup_timeout_sec",60))
    done = set()
    if target.exists():
        old = pd.read_csv(target)
        done = set(zip(old["size"],old["instance"],old["algorithm"],old["repeat"]))
    try:
        for size in sizes:
            for instance_id in range(1 if quick else settings["instances"]):
                grid = np.random.default_rng(config["seed"]+instance_id).random((size,size)) < settings["density"]
                # Fixed density distribution plus a guaranteed L-shaped free route.
                grid[1,:] = False
                grid[:,size-2] = False
                instance = dict(grid_file=write_map(grid,out/"inputs"/f"scaling_{size}_{instance_id}.npy",verify_existing=target.exists()),
                                start=[1,1],goal=[size-2,size-2])
                for algorithm in names:
                    for repeat in range(1 if quick else settings["repeats"]):
                        if (size,instance_id,algorithm,repeat) in done:
                            continue
                        if algorithm in ("ACO","Hybrid") and size > settings["stochastic_max_size"]:
                            result = dict(success=False,error="Skipped: configured stochastic size cap")
                        else:
                            result = runner.run(instance,algorithm,params_for(config,algorithm),config["seed"]+repeat)
                        row = dict(size=size,vertices=size*size,instance=instance_id,repeat=repeat,
                            algorithm=algorithm,source="synthetic fixed-seed density with guaranteed L corridor",
                            density=float(grid.mean()),success=result["success"],
                            runtime_ms=result.get("runtime_ms",float("nan")),error=result.get("error",""))
                        append_row(target,row)
            print(f"Scaling size={size}",flush=True)
    finally:
        runner.close()
    frame = pd.read_csv(target)
    fig,ax = plt.subplots(figsize=(7,5))
    slopes = []
    for algorithm, group in frame[(frame.error.fillna("").eq("") | frame.error.fillna("").str.startswith("No valid endpoint")) & frame.runtime_ms.notna()].groupby("algorithm"):
        med = group.groupby("vertices").runtime_ms.median()
        x,y = np.log10(med.index.to_numpy()),np.log10(np.maximum(med.values,1e-9))
        ax.plot(x,y,"o-",label=algorithm)
        if len(x)>1:
            slope,intercept = np.polyfit(x,y,1)
            slopes.append(dict(algorithm=algorithm,slope=slope,intercept=intercept,sizes=len(x),
                vertices_definition="H*W",note="Completed uncensored attempts including no-path failures; bounded ACO work is not asymptotic complexity."))
    pd.DataFrame(slopes).to_csv(out/"scaling_slopes.csv",index=False)
    x = np.log10(np.array(sizes)**2)
    ax.plot(x,x-x[0], "--",color="gray",label="Reference slope 1 (arbitrary intercept)")
    ax.set(xlabel="log10(H × W)",ylabel="log10(runtime ms)",title="Synthetic scaling; fixed obstacle distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"figures"/"scaling_loglog.png",dpi=300)
    plt.close(fig)


def run_profiling(config,out,names):
    runner = Runner(config["timeout_sec"],config.get("worker_startup_timeout_sec",60))
    size = config.get("profiling", {}).get("size", 64)
    instance_id = config.get("profiling", {}).get("instance", 0)
    path = out/"inputs"/f"scaling_{size}_{instance_id}.npy"
    if not path.exists():
        grid = np.random.default_rng(config["seed"]+instance_id).random((size,size)) < config["scaling"]["density"]
        grid[1,:] = False
        grid[:,size-2] = False
        write_map(grid,path)
    rows = []
    try:
        for algorithm in names:
            instance = dict(grid_file=str(path.resolve()),start=[1,1],goal=[size-2,size-2])
            result = runner.run(instance,algorithm,params_for(config,algorithm),config["seed"],profile=True)
            for row in result.get("profile",[]):
                rows.append(dict(algorithm=algorithm,**row))
            if not result.get("profile"):
                rows.append(dict(algorithm=algorithm,order="unavailable",function=result.get("error",""),calls=0,total_sec=0,cumulative_sec=0))
    finally:
        runner.close()
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"profiling_top5.csv",index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/exp_config.yaml")
    p.add_argument("--out",default="output")
    p.add_argument("--quick",action="store_true")
    p.add_argument("--phase",choices=["all","ablation","scaling","profiling"],default="all")
    args = p.parse_args()
    config = load_config(args.config)
    out = Path(args.out).resolve()
    if out.name == "figures":
        out = out.parent
    (out/"figures").mkdir(parents=True,exist_ok=True)
    restore_output(out)
    names,notes = available()
    if args.phase in ("all","ablation"):
        run_ablation(config,out,args.quick,names)
    if (out/"chosen_parameters.json").exists():
        config["aco"].update(json.loads((out/"chosen_parameters.json").read_text())["parameters"])
    if args.phase in ("all","scaling"):
        run_scaling(config,out,args.quick,names)
    if args.phase in ("all","profiling"):
        run_profiling(config,out,names)
    compact_output(out)


if __name__ == "__main__":
    main()

