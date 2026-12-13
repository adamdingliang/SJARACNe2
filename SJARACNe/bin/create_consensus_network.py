#!/usr/bin/env python3

import sys
import os
import argparse
import math
import logging
import numbers
from contextlib import ExitStack as _ExitStack
from itertools import islice as _islice
import numpy as np
import pathlib
import re
from scipy import stats
import pandas as pd

# Direct source-file execution also needs the checkout root on the import path.
if __package__ in (None, ''):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from SJARACNe.workflow_options import DEFAULT_MIN_RECURRENCE

_UNSET = object()
_ANNOTATION_BATCH_SIZE = 4096
_GENE_BATCH_SIZE = 512


def minimum_recurrence(value):
    """Parse a positive integer recurrence threshold for argparse."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError('minimum recurrence must be an integer')
    if parsed < 1:
        raise argparse.ArgumentTypeError('minimum recurrence must be at least 1')
    return parsed


def consensus_probability(value):
    """Parse the deprecated legacy consensus probability threshold."""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError('consensus p-value must be a number')
    if not math.isfinite(parsed) or not 0.0 < parsed <= 1.0:
        raise argparse.ArgumentTypeError('consensus p-value must be within (0, 1]')
    return parsed


def main():
    """ Handles arguments and invokes the driver function. """
    head_description = '''Create a consensus network based on SJARACNe bootstrap networks.'''
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                     description=head_description)
    parser.add_argument('-a', '--adjmat-dir', metavar='STR', required=True, help='directory with adjacent matrix')
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument(
        '-k', '--min-recurrence', metavar='INT', type=minimum_recurrence,
        help=(
            'minimum number of distinct bootstrap networks containing an edge; '
            'default: {}'.format(DEFAULT_MIN_RECURRENCE)
        ),
    )
    selection_group.add_argument(
        '-p', '--p-value', metavar='FLOAT', type=consensus_probability,
        help=(
            'deprecated legacy normal-approximation p-value threshold; use '
            '--min-recurrence instead'
        ),
    )
    parser.add_argument('-e', '--exp-mat', metavar='STR', required=True, help='expression matrix file')
    parser.add_argument('-o', '--out-dir', metavar='STR', required=True, help='output directory')
    parser.add_argument('-s', '--subnet', metavar='STR', help='file with gene symbols of interest to build a subnet')
    args = parser.parse_args()
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(0)

    logging.basicConfig(level=logging.INFO)
    logging.info('Create an initial consensus network ...')
    selection = {}
    if args.min_recurrence is not None:
        selection['min_recurrence'] = args.min_recurrence
    elif args.p_value is not None:
        logging.warning(
            'Legacy consensus p-value filtering uses a normal approximation; '
            'prefer --min-recurrence.'
        )
        selection['p_value'] = args.p_value
    network = create_consensus_network(
        args.adjmat_dir,
        out_dir=args.out_dir,
        **selection,
    )
    logging.info('Done')
    logging.info('Create an enhanced consensus network ...')
    create_enhanced_consensus_network(args.exp_mat, network, args.out_dir, args.subnet)
    logging.info('All done')


def create_consensus_network(
    adjmat_dir,
    p_value=_UNSET,
    out_dir=None,
    *,
    min_recurrence=None,
):
    """ Create a consensus network based on SJARACNe bootstrap networks
    Args:
        adjmat_dir: directory with adjacent matrix
        p_value: deprecated legacy normal-approximation p-value threshold. An
            explicit None retains the historical Bonferroni behavior.
        out_dir: output directory
        min_recurrence: minimum number of distinct bootstrap networks that
            must contain an ordered edge. When neither selection mode is
            supplied, defaults to 20. Explicit legacy p_value selection is
            unaffected.
    Returns:
        none
    """
    legacy_probability_mode = p_value is not _UNSET
    if legacy_probability_mode and min_recurrence is not None:
        raise ValueError('p_value and min_recurrence are mutually exclusive')

    if not legacy_probability_mode and min_recurrence is None:
        min_recurrence = DEFAULT_MIN_RECURRENCE

    if min_recurrence is not None:
        if (
            isinstance(min_recurrence, bool)
            or not isinstance(min_recurrence, numbers.Integral)
        ):
            raise ValueError('minimum recurrence must be an integer')
        min_recurrence = int(min_recurrence)
        if min_recurrence < 1:
            raise ValueError('minimum recurrence must be at least 1')

    if legacy_probability_mode and p_value is not None:
        try:
            parsed_p_value = float(p_value)
        except (TypeError, ValueError):
            raise ValueError('consensus p-value must be a number')
        if not math.isfinite(parsed_p_value) or not 0.0 < parsed_p_value <= 1.0:
            raise ValueError('consensus p-value must be within (0, 1]')
        p_value = parsed_p_value

    if out_dir is None:
        raise ValueError('out_dir is required')

    total_edge_in_runs = []
    bootstrap_run_num = 0
    parameters = ''
    total_edge_number = {}
    total_mi = {}

    # Processing all bootstrap networks, summarizing them into corresponding variables
    for adj_file in sorted(os.listdir(adjmat_dir)):
        edges_in_run = {}
        duplicate_edge_count = 0
        # Opening each bootstrap file
        with open(pathlib.PurePath(adjmat_dir).joinpath(adj_file), "r") as fadj:
            for line in fadj:
                # Processing header lines
                if line[0] == '>' and bootstrap_run_num == 0:
                    parameters += line
                # Processing non header lines representing the network
                if line[0] != '>':
                    tokens = line.split('\t')
                    # Tokenizing each non header line with tab delimiter
                    hub_id = tokens[0]  # First token is the hub id
                    # Iterating on all adjacent genes: Odd indexes are the connected genes and even indexes are
                    # the corresponding value to the edge between the hub gene and the gene with an odd index
                    # appearing before the value in the tokens list
                    for index in range(1, len(tokens), 2):
                        key = (hub_id, tokens[index])  # Ordered source-target edge
                        mi = float(tokens[index + 1])

                        if not math.isfinite(mi):
                            raise ValueError(
                                "Non-finite MI value for edge {}----{} in bootstrap "
                                "file '{}': {}".format(key[0], key[1], adj_file, mi)
                            )

                        if key in edges_in_run:
                            duplicate_edge_count += 1
                            if edges_in_run[key] != mi:
                                raise ValueError(
                                    "Conflicting MI values for duplicate edge {}----{} in bootstrap "
                                    "file '{}': {} versus {}".format(
                                        key[0], key[1], adj_file, edges_in_run[key], mi
                                    )
                                )
                            continue

                        edges_in_run[key] = mi

        if duplicate_edge_count:
            logging.warning(
                "Ignored %d duplicate edge occurrence(s) in bootstrap file '%s'",
                duplicate_edge_count,
                adj_file,
            )

        total_edge_in_runs.append(len(edges_in_run))
        for key, mi in edges_in_run.items():
            # A bootstrap is one Bernoulli observation for an edge, regardless
            # of how many times a malformed file repeats that edge.
            total_edge_number[key] = total_edge_number.get(key, 0) + 1
            total_mi[key] = total_mi.get(key, 0.0) + mi

        # Increment the bootstrap file index
        bootstrap_run_num += 1

    if bootstrap_run_num == 0:
        raise ValueError(
            "No bootstrap adjacency files found in '{}'.".format(adjmat_dir)
        )

    if min_recurrence is not None and min_recurrence > bootstrap_run_num:
        raise ValueError(
            'minimum recurrence {} exceeds the number of bootstrap networks {}'
            .format(min_recurrence, bootstrap_run_num)
        )

    # Do not leave an output directory behind when input or recurrence
    # validation fails.
    if not os.path.isdir(out_dir):
        os.mkdir(out_dir)

    edge_count = len(total_edge_number)
    p_threshold = None
    mu = None
    sigma = None

    if legacy_probability_mode:
        mu = 0.0
        variance = 0.0
        # Preserve the historical normal approximation for explicit legacy use.
        if edge_count > 0:
            for edge_total in total_edge_in_runs:
                prob = float(edge_total) / float(edge_count)
                mu += prob
                variance += prob * (1 - prob)
        sigma = np.sqrt(variance)

        if edge_count > 0:
            bonferroni_alpha = 0.05 / edge_count
            bonferroni_alpha_text = str(bonferroni_alpha)
        else:
            bonferroni_alpha = None
            bonferroni_alpha_text = 'N/A (no edges tested)'

        p_threshold = bonferroni_alpha if p_value is None else p_value

        with open(pathlib.PurePath(out_dir).joinpath('bootstrap_info_.txt'), 'w') as f_info:
            f_info.write('Total edge tested: {}\n'.format(str(edge_count)))
            f_info.write(
                'Bonferroni corrected (0.05) alpha: {}\n'.format(
                    bonferroni_alpha_text
                )
            )
            f_info.write('mu: {}\n'.format(str(mu)))
            f_info.write('sigma: {}\n'.format(str(sigma)))
    else:
        recurrence_fraction = float(min_recurrence) / float(bootstrap_run_num)
        with open(pathlib.PurePath(out_dir).joinpath('bootstrap_info_.txt'), 'w') as f_info:
            f_info.write('Total edge tested: {}\n'.format(str(edge_count)))
            f_info.write('Consensus selection: minimum recurrence\n')
            f_info.write('Bootstrap networks: {}\n'.format(bootstrap_run_num))
            f_info.write('Minimum recurrence: {}\n'.format(min_recurrence))
            f_info.write(
                'Minimum recurrence fraction: {}\n'.format(
                    '{:.12g}'.format(recurrence_fraction)
                )
            )

    # Writing out the parameters that the bootstrap networks are constructed with plus other
    # parameters that is used to create consensus network
    parameters += '>  Bootstrap No: {}\n'.format(str(bootstrap_run_num))
    if min_recurrence is not None:
        parameters += '>  Consensus selection minimum recurrence\n'
        parameters += '>  Minimum recurrence {} of {}\n'.format(
            min_recurrence,
            bootstrap_run_num,
        )
        parameters += '>  Minimum recurrence fraction {}\n'.format(
            '{:.12g}'.format(float(min_recurrence) / float(bootstrap_run_num))
        )
    parameters += '>  Source: sjaracne2\n'
    out_network_path = pathlib.PurePath(out_dir).joinpath('consensus_network_3col_.txt')
    parameters += '>  Output network: {}\n'.format(out_network_path)
    with open(pathlib.PurePath(out_dir).joinpath('parameter_info_.txt'), 'w') as parameter_file:
        parameter_file.write(parameters)

    # Write the consensus network using the selected recurrence or legacy
    # probability rule.
    with open(out_network_path, 'w') as f_consensus_network:
        header = 'source\ttarget\tMI\n'
        f_consensus_network.write(header)

        # Iterate over all edges in a sorted fashion
        for key in sorted(total_edge_number.keys()):
            # Extract first two gene involving an edge from the key (edge)
            gene1, gene2 = key

            if min_recurrence is not None:
                retain_edge = total_edge_number[key] >= min_recurrence
            else:
                # Explicit legacy mode: retain the historical normal-tail gate.
                z = (
                    float(total_edge_number[key] - mu) / float(sigma)
                    if sigma != 0
                    else 100
                )
                retain_edge = uprob(z) < p_threshold

            if retain_edge:
                # Computing MI corresponding to an edge remaining in the network
                mi = '{0:.4f}'.format(float(total_mi[key]) / float(total_edge_number[key]))
                f_consensus_network.write('{}\t{}\t{}\n'.format(gene1, gene2, mi))
    return out_network_path


def _cache_annotation_rows(expression, nodes, cache):
    """Cache each gene's symbol, centered expression and average-tie ranks."""
    uncached = iter(nodes)
    while batch := list(_islice(uncached, _GENE_BATCH_SIZE)):
        rows = [expression.loc[node].values for node in batch]
        values = np.array([row[1:] for row in rows], dtype=np.float64)
        for node, row in zip(batch, rows):
            cache[node] = (str(row[0]), None)
        sample_count = values.shape[1]
        if sample_count < 4:
            continue

        # Keep SciPy's behavior for constant, nonfinite, ill-conditioned and
        # unusually scaled rows, including overflow in linregress covariance.
        with np.errstate(invalid="ignore", over="ignore", under="ignore"):
            centered = values - values.mean(axis=1, keepdims=True)
            norm = np.linalg.norm(centered, axis=1)
            deviation = norm / math.sqrt(sample_count)
            reliable = (np.isfinite(values).all(axis=1)
                        & (deviation > 1e-8 * np.max(np.abs(values), axis=1))
                        & (deviation > 1e-70) & (deviation < 1e70))
        if not reliable.any():
            continue

        ranks = stats.rankdata(values[reliable], axis=1, method="average")
        ranks -= (sample_count + 1) / 2
        ranks /= np.linalg.norm(ranks, axis=1, keepdims=True)
        normalized = centered[reliable] / norm[reliable, None]
        genes = (node for node, use_batch in zip(batch, reliable) if use_batch)
        for node, unit_expression, unit_ranks, magnitude in zip(genes, normalized, ranks, norm[reliable]):
            cache[node] = (cache[node][0], (unit_expression, unit_ranks, magnitude))


def _rowwise_correlation(left, right):
    """Compute one dot product per edge without constructing an all-pairs matrix."""
    return np.clip(np.einsum("ij,ij->i", np.stack(left), np.stack(right)), -1.0, 1.0)


def _batched_edge_annotations(edges, cache, sample_count):
    """Return four statistics per edge, with None selecting the SciPy path."""
    annotations = [None] * len(edges)
    indices, sources, targets = [], [], []
    for i, (source, target, _) in enumerate(edges):
        left, right = cache[source][1], cache[target][1]
        if left is not None and right is not None:
            indices.append(i)
            sources.append(left)
            targets.append(right)
    if not indices:
        return annotations

    source_expression, source_ranks, source_norms = zip(*sources)
    target_expression, target_ranks, target_norms = zip(*targets)
    pearson = _rowwise_correlation(source_expression, target_expression)
    spearman = _rowwise_correlation(source_ranks, target_ranks)
    norm_ratio = np.divide(target_norms, source_norms)
    slope = pearson * norm_ratio
    degrees = sample_count - 2
    # The same Student t statistic and endpoint guard as scipy.stats.linregress.
    t = np.abs(pearson) * np.sqrt(degrees / ((1 - pearson + 1e-20) * (1 + pearson + 1e-20)))
    p_value = 2 * stats.t.sf(t, degrees)
    results = np.column_stack((pearson, spearman, slope, p_value))

    # A different summation order can affect the last printed digit at a
    # rounding midpoint or turn 0.0000 into -0.0000. Resolve those using SciPy.
    reduction_error = 64 * sample_count * np.finfo(np.float64).eps
    error = reduction_error * np.column_stack((np.ones(len(indices)), np.ones(len(indices)),
                                               np.maximum(1, norm_ratio),
                                               np.full(len(indices), math.sqrt(sample_count))))
    scaled = np.abs(results) * 1e4
    boundary = np.any(np.abs(scaled - (np.floor(scaled) + 0.5)) <= 1e4 * error, axis=1)
    signed_zero = np.any(np.abs(results[:, :3]) <= error[:, :3], axis=1)
    fallback = boundary | signed_zero
    for i, stats_row, use_scipy in zip(indices, results, fallback):
        if not use_scipy:
            annotations[i] = stats_row
    return annotations


def _scipy_edge_annotations(expression, source, target):
    """Preserve the per-edge behavior for exceptional or ambiguous results."""
    left = expression.loc[source].values[1:].astype(float)
    right = expression.loc[target].values[1:].astype(float)
    slope, _, _, p_value, _ = stats.linregress(left, right)
    spearman, _ = stats.spearmanr(left, right)
    pearson, _ = stats.pearsonr(left, right)
    return pearson, spearman, slope, p_value


def create_enhanced_consensus_network(exp_mat, network, out_dir, subnet=None, *, preserve_mi=False):
    """ Add more information to a consensus network to create an enhanced network.
    Args:
        exp_mat (str): path to an expression matrix file
        network (str): path to a consensus network file
        out_dir (str): path to an output directory
        subnet (str, optional): path to a gene symbol file
        preserve_mi (bool): Preserve each finite nonnegative input MI token
            exactly, excluding its line ending. Defaults to historical four-
            decimal formatting; native consensus-before-DPI opts in.
    Return:
        None
    """
    if not os.path.isdir(out_dir):
        os.mkdir(out_dir)

    # Build output file name based on input network file path
    network_file_name = os.path.basename(network)
    input_net_name_tokens = re.split(r"_|\.", network_file_name)
    out_file_name = ("_".join(input_net_name_tokens[0:2]) + "_ncol_" +
                     "_".join(input_net_name_tokens[3:len(input_net_name_tokens) - 1]))
    header = ("source", "target", "source.symbol", "target.symbol", "MI", "pearson",
              "spearman", "slope", "p-value")

    subnet_symbols = set()
    if subnet:
        with open(subnet) as subnet_file:
            subnet_symbols = {line.strip() for line in subnet_file}

    expression = pd.read_csv(exp_mat, sep="\t", index_col=0)
    sample_count = expression.shape[1] - 1
    cache = {}
    with _ExitStack() as stack:
        fnet = stack.enter_context(open(network, "r"))
        fnet.readline()
        fout = stack.enter_context(open(pathlib.PurePath(out_dir).joinpath(out_file_name + ".txt"), "w"))
        out_subnet = None
        if subnet:
            subnet_path = pathlib.PurePath(out_dir).joinpath("sub_" + out_file_name + ".txt")
            out_subnet = stack.enter_context(open(subnet_path, "w"))
        fout.write("\t".join(header) + "\n")

        while batch := list(_islice(fnet, _ANNOTATION_BATCH_SIZE)):
            edges = []
            for line in batch:
                tokens = line.split("\t")
                mi_token = tokens[2].rstrip("\r\n")
                mi = float(mi_token)
                if preserve_mi and (not math.isfinite(mi) or mi < 0):
                    raise ValueError("Preserved MI must be finite and nonnegative")
                edges.append((tokens[0], tokens[1], mi_token if preserve_mi else f"{mi:.4f}"))

            missing = dict.fromkeys(node for edge in edges for node in edge[:2] if node not in cache)
            _cache_annotation_rows(expression, missing, cache)
            annotations = _batched_edge_annotations(edges, cache, sample_count)
            for (source, target, mi), values in zip(edges, annotations):
                gene1, gene2 = cache[source][0], cache[target][0]
                if values is None:
                    values = _scipy_edge_annotations(expression, source, target)
                row = (source, target, gene1, gene2, mi, *(f"{value:.4f}" for value in values))
                line = "\t".join(row) + "\n"
                fout.write(line)
                if out_subnet is not None and (gene1 in subnet_symbols or gene2 in subnet_symbols):
                    out_subnet.write(line)


def uprob(n):
    """ Implemented in statistics.py module inspired by Statistics::Distributions::uprob function in perl.
    Args:
        n (float): z-score
    Returns:
        p (float): p value
    """
    p = 0
    if abs(n) < 1.9:
        p = (1 + abs(n) * (0.049867347 + abs(n) * (
            0.0211410061 + abs(n) * 0.0032776263 + abs(n)
            * (0.0000380036 + abs(n) * (0.0000488906 + abs(n) * 0.000005383))))) ** (-16) / 2
    elif abs(n) <= 100:
        for i in range(18, 0, -1):
            p = i / (abs(n) + p)
        p = math.exp(-0.5 * abs(n) * abs(n)) / math.sqrt(2 * math.pi) / (abs(n) + p)
    if n < 0:
        p = 1 - p
    return p


if __name__ == '__main__':
    main()
