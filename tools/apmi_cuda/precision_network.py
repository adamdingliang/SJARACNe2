"""Compare experimental AP-MI scoring modes through native consensus and DPI."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess


PRECISIONS = ("fp64", "fp32")
MIN_RECURRENCE = 20


def read_rank_map(path):
    """Resolve GPU row indexes to native accession IDs and input source order."""
    ranks, sources = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        kind, raw_index, accession = line.split("\t")
        index = int(raw_index)
        if not accession or "\r" in accession or accession.startswith(">"):
            raise ValueError(f"Invalid rank-map accession {accession!r}")
        if kind == "rank" and not sources and index == len(ranks):
            ranks.append(accession)
        elif kind == "source" and 0 <= index < len(ranks) and ranks[index] == accession:
            sources.append(index)
        else:
            raise ValueError(f"Invalid rank-map entry {line!r}")
    if not ranks or len(set(ranks)) != len(ranks) or len(set(sources)) != len(sources) or not sources:
        raise ValueError("Rank map must contain unique rank labels and a nonempty, unique source order")
    return ranks, sources


def write_raw_adjacency(input_path, output_path, ranks, sources):
    """Materialize the native input layout, retaining the scorer's weight strings."""
    row_parts = {index: [ranks[index]] for index in sources}
    seen = set()
    size = len(ranks)
    with input_path.open(encoding="utf-8") as input_file:
        if input_file.readline().rstrip("\r\n") != "source\ttarget\tmi":
            raise ValueError(f"Invalid pair-file header in {input_path}")
        for line_no, line in enumerate(input_file, 2):
            try:
                source_text, target_text, weight = line.rstrip("\r\n").split("\t")
                source, target = int(source_text), int(target_text)
                if not 0 <= target < size or source == target or not math.isfinite(float(weight)):
                    raise ValueError("invalid target or score")
                row_parts[source].extend((ranks[target], weight))
            except (ValueError, KeyError) as error:
                raise ValueError(f"Invalid pair in {input_path}:{line_no}") from error
            key = source * size + target
            if key in seen:
                raise ValueError(f"Repeated pair in {input_path}:{line_no}")
            seen.add(key)

    with output_path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(">  DPI tolerance 1\n")
        for parts in row_parts.values():
            output.write("\t".join(parts) + "\n")
    return seen


def describe_pair(key, ranks):
    source, target = divmod(key, len(ranks))
    return ranks[source], ranks[target]


def write_consensus_inputs(args, ranks, sources):
    """Build both manifests and track support differences without a dense matrix."""
    manifests = {}
    raw_dirs = {}
    for precision in PRECISIONS:
        # Keep the large native replay inputs next to the temporary pair files.
        raw_dirs[precision] = args.pairs_dir / f"native-raw-{precision}"
        raw_dirs[precision].mkdir()
        manifests[precision] = args.output / f"inputs-{precision}.txt"
        paths = [raw_dirs[precision] / f"{seed}.adj" for seed in range(1, args.seeds + 1)]
        manifests[precision].write_text("".join(f"{path}\n" for path in paths), encoding="utf-8")

    delta = Counter()
    results = []
    for seed in range(1, args.seeds + 1):
        reference, candidate = (
            write_raw_adjacency(
                args.pairs_dir / precision / f"{seed}.tsv",
                raw_dirs[precision] / f"{seed}.adj", ranks, sources
            )
            for precision in PRECISIONS
        )
        dropped, added = reference - candidate, candidate - reference
        delta.subtract(dropped)
        delta.update(added)
        results.append({"seed": seed, "fp64_pairs": len(reference), "fp32_pairs": len(candidate),
                        "fp64_only": len(dropped), "fp32_only": len(added)})
    delta = {key: value for key, value in delta.items() if value}
    with (args.output / "recurrence-deltas.tsv").open("x", encoding="utf-8", newline="\n") as out:
        out.write("source\ttarget\tfp32_minus_fp64\n")
        for key, change in sorted(delta.items()):
            source, target = describe_pair(key, ranks)
            out.write(f"{source}\t{target}\t{change}\n")
    return manifests, results, delta


def native_replay(args, manifest, precision, stage):
    output = args.output / f"{stage}-{precision}.adj"
    log = args.output / f"{stage}-{precision}.log"
    command = [args.native, "--consensus-inputs", manifest, "--min-recurrence", str(MIN_RECURRENCE),
               "-i", args.expression, "-s", args.hubs, "-l", args.hubs, "-H", args.config,
               "-N", "40", "-o", output]
    command += ["-e", "1"] if stage == "pre-dpi" else ["--dynamic-dpi"]
    with log.open("x", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=args.output, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"Native {stage} failed for {precision}; see {log}")
    return output


def read_network(path, ranks, sources):
    ids = {accession: index for index, accession in enumerate(ranks)}
    size = len(ids)
    rows, weights = [], {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith(">") and not rows:
                continue
            source, *edges = line.rstrip("\r\n").split("\t")
            source_id = ids[source]
            rows.append(source_id)
            if len(edges) % 2:
                raise ValueError(f"Invalid adjacency row for {source!r} in {path}")
            for i in range(0, len(edges), 2):
                key = source_id * size + ids[edges[i]]
                weight = float(edges[i + 1])
                if key in weights or not math.isfinite(weight):
                    raise ValueError(f"Invalid consensus edge from {source!r} in {path}")
                weights[key] = weight
    if rows != sources:
        raise ValueError(f"Native output source order does not match the rank map in {path}")
    return weights


def compare_networks(stage, reference, candidate, ranks, output):
    fp64_only = reference.keys() - candidate.keys()
    fp32_only = candidate.keys() - reference.keys()
    common = reference.keys() & candidate.keys()
    with (output / f"{stage}-edge-changes.tsv").open("x", encoding="utf-8", newline="\n") as out:
        out.write("source\ttarget\tonly_in\n")
        for only_in, keys in (("fp64", fp64_only), ("fp32", fp32_only)):
            for key in sorted(keys):
                source, target = describe_pair(key, ranks)
                out.write(f"{source}\t{target}\t{only_in}\n")
    return {
        "fp64_edges": len(reference), "fp32_edges": len(candidate), "fp64_only": len(fp64_only),
        "fp32_only": len(fp32_only), "shared_edges": len(common),
        "shared_changed_weights": sum(reference[key] != candidate[key] for key in common),
        "shared_max_abs_weight_change": max((abs(reference[key] - candidate[key]) for key in common), default=0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("row-map", "pairs-dir", "output", "native", "expression", "hubs", "config"):
        parser.add_argument(f"--{name}", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--seeds", type=int, default=100)
    args = parser.parse_args()
    if args.seeds < MIN_RECURRENCE:
        parser.error(f"--seeds must be at least the default recurrence threshold ({MIN_RECURRENCE})")
    ranks, sources = read_rank_map(args.row_map)
    args.output.mkdir(parents=True)
    manifests, per_seed, delta = write_consensus_inputs(args, ranks, sources)
    networks = {}
    metrics = {
        "seeds": args.seeds, "minimum_recurrence": MIN_RECURRENCE,
        "sources": len(sources), "rank_rows": len(ranks), "per_seed_retention": per_seed,
        "seeds_with_cutoff_differences": sum(bool(row["fp64_only"] + row["fp32_only"]) for row in per_seed),
        "fp64_only_seed_pair_events": sum(row["fp64_only"] for row in per_seed),
        "fp32_only_seed_pair_events": sum(row["fp32_only"] for row in per_seed),
        "pairs_with_changed_recurrence": len(delta),
        "maximum_abs_recurrence_change": max(map(abs, delta.values()), default=0),
    }
    for stage in ("pre-dpi", "final"):
        networks[stage] = [read_network(native_replay(args, manifests[precision], precision, stage), ranks, sources)
                           for precision in PRECISIONS]
        metrics[stage] = compare_networks(stage, *networks[stage], ranks, args.output)
    pre64, pre32 = networks["pre-dpi"]
    final64, final32 = networks["final"]
    metrics["shared_pre_dpi_edges_with_different_final_retention"] = len(
        (final64.keys() ^ final32.keys()) & (pre64.keys() & pre32.keys())
    )
    summary = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    (args.output / "comparison.json").write_text(summary, encoding="utf-8")
    print(json.dumps({key: value for key, value in metrics.items() if key != "per_seed_retention"}, indent=2))


if __name__ == "__main__":
    main()
