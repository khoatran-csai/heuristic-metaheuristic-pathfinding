"""Keep figures and CSV tables visible; archive supporting run data."""
import argparse
import hashlib
from pathlib import Path
import zipfile

RAW_FILES = {
    "data_discovery.json", "benchmark_raw.csv", "benchmark_summary.md", "ablation_results.csv",
    "tuning_results.csv", "chosen_parameters.json", "scenario_split.json",
    "environment_info.json", "requirements-lock.txt", "verification.json",
    "benchmark_manifest.json", "ablation_manifest.json", "scaling_manifest.json",
    "scaling_results.csv", "scaling_slopes.csv", "profiling_top5.csv",
    "profiling_top5.md",
}
LEGACY_REPORTS = {"RESULTS_MEMBER4.md", "RESULT_MEMBER4.md", "result-summarize.md"}
RAW_FILES.update(LEGACY_REPORTS)
ARCHIVE = "run_data.zip"


def _inside(root, path):
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Output path escapes its directory: {path}")
    return resolved


def restore_output(out):
    """Restore missing support files before planning, resuming, or plotting."""
    out = Path(out).resolve()
    archive = out / ARCHIVE
    if not archive.exists():
        return
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            if member.filename in LEGACY_REPORTS:
                continue
            target = _inside(out, out / member.filename)
            if target.exists() or member.is_dir():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, target.open("wb") as dest:
                dest.write(source.read())


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact_output(out):
    """Verify the archive before removing any loose support files."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    restore_output(out)
    candidates = []
    for path in out.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(out)
        if rel.parts[0] in {"inputs", "logs", ".matplotlib"} or (
                len(rel.parts) == 1 and (path.name in RAW_FILES or path.suffix == ".log")):
            _inside(out, path)
            candidates.append(path)
    if not candidates:
        return
    hashes = {str(p.relative_to(out).as_posix()): _digest(p) for p in candidates}
    temporary = out / (ARCHIVE + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in candidates:
            bundle.write(path, path.relative_to(out).as_posix())
    with zipfile.ZipFile(temporary) as bundle:
        if bundle.testzip() is not None:
            raise OSError("Archive checksum verification failed; original files retained.")
        for name, digest in hashes.items():
            if hashlib.sha256(bundle.read(name)).hexdigest() != digest:
                raise OSError("Archive data verification failed; original files retained.")
    for path in candidates:
        if _digest(path) != hashes[path.relative_to(out).as_posix()]:
            raise OSError("Output changed during packaging; original files retained.")
    temporary.replace(out / ARCHIVE)
    for path in candidates:
        try:
            _inside(out, path).unlink()
        except PermissionError:
            # A live PowerShell Tee-Object log can deny deletion on Windows.
            # Its verified archive copy is safe; retry cleanup on the next pass.
            continue
    for path in sorted(out.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir() and path.name != "figures":
            _inside(out, path)
            try:
                path.rmdir()
            except OSError:
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="output")
    args = parser.parse_args()
    compact_output(args.out)
    print(f"Figures and CSV tables kept in {Path(args.out).resolve()}; support data saved in {ARCHIVE}.")

