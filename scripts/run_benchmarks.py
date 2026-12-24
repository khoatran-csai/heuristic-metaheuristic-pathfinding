"""Run reproducible test benchmarks after tuning; all changes remain local."""
import argparse
import json
from pathlib import Path
from experiment_common import *


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/exp_config.yaml")
    parser.add_argument("--runs", type=int)
    parser.add_argument("--out", default="output")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    runs = args.runs or (config["quick"]["runs"] if args.quick else config["runs"])
    if runs < 30 and not args.quick:
        parser.error("Report runs require at least 30 stochastic repetitions; use --quick for smoke tests.")
    config["runs"] = runs
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    restore_output(out)
    selected = out/"chosen_parameters.json"
    if selected.exists():
        config["aco"].update(json.loads(selected.read_text())["parameters"])
    names, notes = available()
    config["quick_mode"] = args.quick
    target = out/"benchmark_raw.csv"
    manifest = out/"benchmark_manifest.json"
    if target.exists():
        if not args.resume:
            raise FileExistsError(f"{target} exists; use --resume or a fresh --out.")
        if not manifest.exists() or not same_run_config(json.loads(manifest.read_text())["config"], config):
            raise ValueError("Resume configuration mismatch; choose a fresh output directory.")
    instances = discover(config, out, args.quick, verify_existing=args.resume)
    # Resume only the same data/config; refusing mismatches avoids mixed experiments.
    signature = hashlib.sha256(json.dumps(dict(config=config,instances=instances,names=names),sort_keys=True).encode()).hexdigest()
    manifest = out/"benchmark_manifest.json"
    if args.resume and target.exists():
        stored = json.loads(manifest.read_text())
        # Verify the original signature before migrating a retired config block.
        signed_instances = instances if "input_hashes" in stored else [
            {k:v for k,v in item.items() if k != "grid_sha256"} for item in instances]
        expected = hashlib.sha256(json.dumps(dict(config=stored["config"], instances=signed_instances, names=names), sort_keys=True).encode()).hexdigest()
        # The signature covers absolute paths, so on another machine rely on grid hashes.
        same_inputs = (stored.get("input_hashes") == {x["instance_id"]:x["grid_sha256"] for x in instances}
                       and stored.get("planners", names) == names)
        if stored["signature"] != expected and not same_inputs:
            raise ValueError("Resume configuration/data mismatch; choose a fresh output directory.")
        previous = pd.read_csv(target)
        done = set(zip(previous.instance_id, previous.algorithm, previous.run_id))
    else:
        previous = pd.DataFrame()
        done = set()
        if target.exists():
            raise FileExistsError(f"{target} exists; use --resume or a fresh --out.")
    manifest.write_text(json.dumps(dict(signature=signature, config=config, planners=names, input_hashes={x["instance_id"]:x["grid_sha256"] for x in instances}),indent=2),encoding="utf-8")
    if not (out/"environment_info.json").exists():
        metadata(config,out,names,notes)
    runner = Runner(config["timeout_sec"], config.get("worker_startup_timeout_sec",60))
    try:
        for instance in [x for x in instances if x["split"] == "test"]:
            baseline = None
            if (instance["instance_id"], "A*", 0) in done:
                saved = previous[(previous.instance_id == instance["instance_id"]) & (previous.algorithm == "A*")].iloc[0]
                reference = saved.cost if saved.success else None
            elif "A*" in names:
                baseline = runner.run(instance,"A*",params_for(config,"A*"),config["seed"])
                reference = baseline.get("cost") if baseline.get("success") else None
            else:
                reference = None
            for algorithm in names:
                for i in range(1 if algorithm in ("A*","Theta*") else runs):
                    if (instance["instance_id"],algorithm,i) in done:
                        continue
                    row = run_row(runner,instance,algorithm,params_for(config,algorithm),config["seed"]+i,i,reference,result=baseline if algorithm == "A*" else None)
                    row["movingai_reference"] = instance["movingai_reference"]
                    row["reference_astar_cost"] = reference
                    append_row(target,row)
            print(f'Completed {instance["instance_id"]}',flush=True)
    finally:
        runner.close()
    raw = summarize_csv(out)
    from plot_results import plot_benchmarks
    plot_benchmarks(out,raw)
    compact_output(out)
    print(f"Saved {len(raw)} runs to {out}",flush=True)


if __name__ == "__main__":
    main()

