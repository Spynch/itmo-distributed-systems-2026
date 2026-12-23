"""Portable helpers for the presentation commands in the root Makefile."""

import csv
import io
import sys
import tempfile
import webbrowser
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

from scripts import matrix, plot
from tests import check_results


def show_help():
    for line in Path("Makefile").read_text(encoding="utf-8").splitlines():
        rule, marker, description = line.partition("## ")
        if marker:
            target = rule.partition(":")[0]
            print(f"  make {target:<16} {description}" if target else f"\n{description}")


def show_plan(options):
    with redirect_stdout(io.StringIO()) as output:
        status = matrix.main(["--dry-run", *options])
    if status:
        raise SystemExit(status)
    print(output.getvalue().splitlines()[0])


def series_dir(path):
    if path:
        return Path(path)
    # Series names start with the UTC timestamp assigned by SeriesFiles.
    latest = max(Path("results").glob("series-*/runs.csv"), default=None)
    if latest is None:
        raise SystemExit("Нет серий в results. Запустите make local или задайте SERIES=путь.")
    return latest.parent


def show_runs(path, *, sample=False):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if sample:
        algorithms = ["broadcast", "broadcast_pull"]
        rows = [r for r in rows if (r["loss"], r["down"], r["seed"]) == ("0.2", "20", "42")
                and r["algorithm"] in algorithms]
        rows.sort(key=lambda r: r["algorithm"])
        if [r["algorithm"] for r in rows] != algorithms:
            raise SystemExit(f"{path}: expected one trial per algorithm for loss=0.2 down=20 seed=42")
    else:
        print(path)
    print("algorithm       available  delivered  sent  queries  t100_ms")
    for row in rows:
        t100 = f"{float(row['t100_ms']):.2f}" if row["t100_ms"] else ""
        print(f"{row['algorithm']:<15} {row['available']:>9}  {row['delivered']:>9}  "
              f"{row['sent']:>4}  {row['queries']:>7}  {t100:>7}")


def unpack(name, directory):
    with zipfile.ZipFile(Path("research") / f"{name}.zip") as archive:
        archive.extractall(directory)
    series = sorted(p for p in Path(directory).glob("series-*") if p.is_dir())
    if len(series) != 11:
        raise SystemExit(f"{name}.zip: expected 11 series, found {len(series)}")
    return series


def verify(name):
    with tempfile.TemporaryDirectory() as directory:
        trials = reports = 0
        series = unpack(name, directory)
        for path in series:
            result = check_results.validate_series(path, require_native_delivery=True)
            for notice in result.notices:
                print(f"{path.name}: {notice}", file=sys.stderr)
            if result.issues:
                raise SystemExit(f"{name}.zip / {path.name}: " + "\n".join(result.issues))
            trials += result.trials
            reports += result.node_reports
        print(f"{name}.zip: {len(series)} series, {trials} trials, {reports} node reports OK")


def main(args):
    match args:
        case ["help"]:
            show_help()
        case ["plan", *options]:
            show_plan(options)
        case ["sample"]:
            show_runs(Path("research/runs.csv"), sample=True)
        case ["runs", path]:
            show_runs(series_dir(path) / "runs.csv")
        case ["check", path]:
            return check_results.main(["--require-native-delivery", str(series_dir(path))])
        case ["open", *pages]:
            for page in pages:
                url = page if page.startswith("http://") else Path(page).resolve(strict=True).as_uri()
                if not webbrowser.open_new_tab(url):
                    raise SystemExit(f"Open in a browser: {url}")
        case ["verify", *names]:
            for name in names:
                verify(name)
        case ["plot-archive", out]:
            with tempfile.TemporaryDirectory() as directory:
                unpack("measurements", directory)
                return plot.main([directory, "--out", out, "--step-ms", "2"])
        case _:
            raise SystemExit("Run make help for available commands")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
