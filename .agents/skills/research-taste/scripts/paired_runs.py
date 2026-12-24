"""Audit paired runs with Python 3.9+. Optional plotting uses Matplotlib and NumPy."""
import argparse
import csv
import hashlib
import json
import math
import random
import statistics as stats
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


def unique_keys(items):
    row = dict(items)
    if len(row) != len(items):
        raise ValueError("Repeated JSON field")
    return row


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".jsonl":
            for line, text in enumerate(stream, 1):
                if text.strip():
                    try:
                        obj = json.loads(text, object_pairs_hook=unique_keys)
                    except ValueError as err:
                        raise ValueError(f"Line {line}: {err}") from err
                    if not isinstance(obj, dict):
                        raise ValueError(f"Line {line} must be a JSON object")
                    yield line, obj
        else:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)) or any(not f for f in fields):
                raise ValueError("CSV needs unique nonempty headers")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"Malformed CSV near line {reader.line_num}")
                yield reader.line_num, row


def field(row, key):
    v = row.get(key)
    if isinstance(v, (dict, list, bool)):
        raise ValueError(f"Expected a scalar in {key}")
    return "" if v is None else str(v).strip()


def normalize(row, metric, default_unit):
    value = float(field(row, metric))
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {metric}")
    unit = field(row, "unit") or default_unit
    if unit in ("fraction", "%", "percent"):
        if unit == "fraction":
            # Avoid turning equivalent entries such as 0.29 and 29% into a loss.
            value = float(Decimal(str(value)) * 100)
        if not 0 <= value <= 100:
            raise ValueError(f"Out-of-range {metric}")
        return value, "%"
    if not unit:
        raise ValueError("Missing unit. Supply a unit column or --unit")
    return value, unit


def summarize(pairs, args):
    deltas = [p["delta"] for p in pairs]
    result = dict(n=len(pairs), baseline_mean=stats.mean(p["baseline"] for p in pairs),
                  method_mean=stats.mean(p["method"] for p in pairs),
                  mean_delta=stats.mean(deltas),
                  sample_sd_delta=stats.stdev(deltas) if len(pairs) > 1 else None,
                  improved=sum((d > 0 if args.direction == "higher" else d < 0) for d in deltas),
                  tied=deltas.count(0))
    if args.bootstrap and len(deltas) > 1:
        rng = random.Random(args.rng_seed)
        means = [stats.fmean(rng.choices(deltas, k=len(deltas))) for _ in range(args.bootstrap)]
        q = stats.quantiles(means, n=40, method="inclusive")
        result["paired_mean_percentile_95"] = [q[0], q[-1]]
    return result


def analyze(args):
    """Return every row's disposition, complete pairs and group-level summaries."""
    groups, keys = tuple(args.group_by), tuple(args.pair_by)
    dimensions = groups + keys
    if len(set(dimensions)) != len(dimensions) or set(dimensions) & {
        "model", "status", "unit", args.metric, "baseline", "method", "delta",
        "baseline_line", "method_line", "delta_unit", "raw", "line", "outcome",
        "normalized_unit", "value", "step", "split"
    }:
        raise ValueError("Group and pair columns must be distinct and separate from results")
    if args.metric in {"model", "seed", "status", "unit", "split", "step"}:
        raise ValueError("Choose a measurement column as --metric")
    if args.method == args.baseline:
        raise ValueError("Choose two different models")
    if args.bootstrap and args.bootstrap < 1000:
        raise ValueError("Use at least 1000 bootstrap draws or omit --bootstrap")
    models = (args.baseline, args.method)
    filters = {"step": args.step, "split": args.split}
    audit, pairs, summaries = [], [], []
    by_group = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    contexts = defaultdict(set)
    for line, row in records(args.input):
        model, status = field(row, "model"), field(row, "status")
        entry = dict(line=line, model=model, status=status, raw=field(row, args.metric),
                     unit=field(row, "unit"), outcome="filtered")
        entry.update({k: field(row, k) for k in (*dimensions, *filters)})
        audit.append(entry)
        if not model:
            raise ValueError(f"Missing model at line {line}")
        if model not in models:
            continue
        if any(not field(row, k) for k in filters):
            raise ValueError(f"Missing step or split at line {line}")
        if any(field(row, k) != v for k, v in filters.items()):
            continue
        for k in ("dataset", "task", "benchmark", "fold", "metric", "seed"):
            if k not in dimensions and k != args.metric:
                contexts[k].add(field(row, k))
        group = tuple(field(row, k) for k in groups)
        key = tuple(field(row, k) for k in keys)
        if "" in group + key or not status:
            raise ValueError(f"Missing grouping key, pairing key or status at line {line}")
        bucket = by_group[group][key][model]
        entry["outcome"] = "failed" if status != args.ok_status else "pending"
        if entry["outcome"] == "pending":
            try:
                entry["value"], entry["normalized_unit"] = normalize(row, args.metric, args.unit)
            except ValueError as err:
                raise ValueError(f"Line {line}: {err}") from err
        # Collapse only exact records. Different run IDs or retries need a decision.
        signature = json.dumps(row, sort_keys=True, ensure_ascii=False)
        if any(previous == signature for previous, _ in bucket):
            entry["outcome"] = "duplicate"
        else:
            bucket.append((signature, entry))

    varying = [k for k, vs in contexts.items() if len(vs) > 1]
    if varying:
        raise ValueError(f"Stratify or pair on varying columns: {', '.join(varying)}")
    for group, buckets in sorted(by_group.items()):
        meta = dict(zip(groups, group))
        matched, units = [], set()
        counts = {m: Counter() for m in models}
        for key, observations in sorted(buckets.items()):
            chosen = []
            for model in models:
                candidates = [e for _, e in observations[model]]
                if not candidates:
                    counts[model]["missing"] += 1
                    continue
                if len(candidates) > 1:
                    for e in candidates:
                        e["outcome"] = "conflict"
                    counts[model]["conflict"] += 1
                    continue
                e = candidates[0]
                if e["outcome"] == "failed":
                    counts[model]["failed"] += 1
                    continue
                units.add(e["normalized_unit"])
                chosen.append(e)
            if len(chosen) < 2:
                for e in chosen:
                    e["outcome"] = "unpaired"
                    counts[e["model"]]["unpaired"] += 1
                continue
            if len(units) != 1:
                raise ValueError(f"Incompatible units in {meta}: {sorted(units)}")
            base, method = chosen
            for e in chosen:
                e["outcome"] = "included"
                counts[e["model"]]["included"] += 1
            unit = base["normalized_unit"]
            matched.append({**meta, **dict(zip(keys, key)), "baseline_line": base["line"],
                            "method_line": method["line"], "baseline": base["value"],
                            "method": method["value"], "delta": method["value"] - base["value"],
                            "unit": unit, "delta_unit": "pp" if unit == "%" else unit})
        if len(units) > 1:
            raise ValueError(f"Incompatible units in {meta}: {sorted(units)}")
        summary = summarize(matched, args) if matched else {"n": 0}
        summaries.append(dict(group=meta, counts=counts, unit=matched[0]["unit"] if matched else None,
                              delta_unit=matched[0]["delta_unit"] if matched else None, **summary))
        pairs.extend(matched)
    return audit, pairs, summaries


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_pairs(out, pairs, summaries, args):
    """Render the same complete pairs and means used in the exported tables."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    base_font_size = 9.0
    style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": base_font_size,
        "axes.titlesize": base_font_size + 0.6,
        "axes.titleweight": "bold",
        "axes.titlepad": 6.0,
        "axes.labelsize": base_font_size,
        "axes.labelpad": 4.0,
        "axes.edgecolor": "#2D3748",
        "axes.linewidth": 0.8,
        "axes.labelcolor": "#2D3748",
        "xtick.labelsize": base_font_size - 0.6,
        "ytick.labelsize": base_font_size - 0.6,
        "xtick.color": "#2D3748",
        "ytick.color": "#2D3748",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "legend.frameon": False,
        "legend.fontsize": base_font_size - 0.6,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "lines.markersize": 4.4,
        "grid.color": "#CBD5E0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.45,
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "text.parse_math": False,
    }

    start = 0
    with mpl.rc_context(style):
        for index, summary in enumerate(summaries, 1):
            n = summary["n"]
            rows = sorted(pairs[start:start + n], key=lambda p: p["delta"])
            start += n
            keys = ["/".join(p[k] for k in args.pair_by) for p in rows]
            named = n <= 10 and max(map(len, keys)) <= 10
            fig, ax = plt.subplots(figsize=(3.25, 1.85 + 0.14 * min(n, 10)))
            try:
                mean = summary["mean_delta"]
                ax.axvline(0, color="#718096", lw=0.9)
                ax.axvline(mean, color="#C44E52", ls="--", lw=1.2,
                           label=f"Mean {mean:+.3g} {summary['delta_unit']}  (n = {n})")
                ax.scatter([p["delta"] for p in rows], range(1, n + 1),
                           s=23 if named else 9, color="#2B6CB0", zorder=3)
                ax.margins(x=.12)
                ax.set_ylim(.5, n + .5)
                if named:
                    ax.set_yticks(range(1, n + 1), labels=keys)
                    ax.set_ylabel("/".join(args.pair_by))
                else:
                    ax.set_ylabel("Pair rank")
                    ax.set_yticks(sorted({1, (n + 1) // 2, n}))
                ax.set_xlabel(f"{args.method} − {args.baseline} ({summary['delta_unit']})")
                group = ", ".join(f"{k}={v}" for k, v in summary["group"].items())
                ax.set_title(f"{args.metric} · {args.direction} is better" + (f"\n{group}" if group else ""),
                             pad=22)
                ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), borderaxespad=0)
                ax.spines[["top", "right"]].set_visible(False)
                stem = out / f"paired_{index:02d}"
                for ext in (".pdf", ".svg", ".png"):
                    fig.savefig(stem.with_suffix(ext))
            finally:
                plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV or JSONL, one row per run and measurement")
    for name in ("baseline", "method", "metric", "split", "step"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--direction", choices=("higher", "lower"), required=True)
    parser.add_argument("--ok-status", default="ok")
    parser.add_argument("--unit", help="Fallback for missing units. Use fraction, percent or a physical unit")
    parser.add_argument("--pair-by", nargs="+", default=["seed"])
    parser.add_argument("--group-by", nargs="+", default=[])
    parser.add_argument("--bootstrap", type=int, default=0, help="Paired percentile draws for independent pairs")
    parser.add_argument("--rng-seed", type=int, default=0)
    parser.add_argument("--plot", action="store_true", help="Save paired difference plots per group")
    parser.add_argument("--outdir", type=Path, required=True, help="New or empty directory")
    args = parser.parse_args(argv)
    out = args.outdir
    try:
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError(f"Choose a new or empty output directory: {out}")
        audit, pairs, summaries = analyze(args)
        counts = Counter(e["outcome"] for e in audit)
        provisional = bool(counts["conflict"] or not pairs or any(s["n"] == 0 for s in summaries))
        manifest = dict(source=str(args.input), sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                        provisional=provisional,
                        options={k: v for k, v in vars(args).items() if k not in ("input", "outdir")},
                        contrast="method - baseline", row_counts=counts, groups=summaries)
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "audit.csv", audit, ["line", "model"] + args.group_by + args.pair_by + [
            "step", "split", "status", "raw", "unit", "value", "normalized_unit", "outcome"])
        write_csv(out / "pairs.csv", pairs, args.group_by + args.pair_by + [
            "baseline_line", "method_line", "baseline", "method", "delta", "unit", "delta_unit"])
        (out / "summary.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2,
                                                     allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, OSError, csv.Error) as err:
        parser.error(str(err))
    print(f"{len(pairs)} pairs across {len(summaries)} groups. Row counts: {dict(counts)}")
    if provisional:
        parser.exit(2, "Review audit.csv: conflicting records or no usable pairs. Results are provisional.\n")
    if args.plot:
        try:
            plot_pairs(out, pairs, summaries, args)
        except ImportError as err:
            parser.error(f"Tables saved. Plotting needs matplotlib>=3.6 and numpy. {err}")


if __name__ == "__main__":
    main()
