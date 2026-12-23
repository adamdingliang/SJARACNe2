"""Task-boundary plumbing for the standalone WDL workflow, not an inference engine.

Scientific work stays in the existing native program, input QC and consensus
module. Requests arrive as JSON, never as shell-interpolated user arguments.
"""
import argparse
import csv
import math
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .QC_input import validate_inputs
from ..workflow_options import DEFAULT_PARAMETERS_FILE, OPTION_NAMES, integer, resolve_options


PACKAGE = Path(__file__).resolve().parents[1]
SCHEMA = "sjaracne-wdl-parameters-v3"
CUDA_DEVICE_PREFIX = "[MI] CUDA device: "
CUDA_CONFIGURATION = {"lanes_per_pair": 8, "score_precision": "fp32", "split_precision": "fp64"}
CUDA_BATCH_SEED_PREFIX = "[BATCH] seed="
COLLECTOR_PREFIX = "[COLLECTOR] "
COLLECTOR_SEED = re.compile(r"\[COLLECTOR\] seed=([1-9][0-9]*) edges=([0-9]+)")


def sha256(path):
    """Hash file bytes without loading the whole task artifact into memory.

    Args:
        path (str or Path): File to fingerprint.

    Returns:
        str: Hexadecimal SHA-256 digest of the file contents.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    """Read a task-boundary JSON object, rejecting non-finite constants.

    Args:
        path (str or Path): UTF-8 JSON request, settings or provenance file.

    Returns:
        dict: Decoded JSON object.

    Raises:
        ValueError: The JSON is malformed, contains NaN/Infinity constants or
            has a non-object root.
    """
    def reject_constant(value):
        raise ValueError("Non-finite JSON number: " + value)
    with Path(path).open(encoding="utf-8") as handle:
        value = json.load(handle, parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError("A JSON object is required")
    return value


def write_json(path, value):
    """Create a JSON artifact without overwriting an existing task output.

    Args:
        path (str or Path): Destination file in the task's working directory.
        value (object): JSON-serializable data, excluding non-finite numbers.

    Raises:
        FileExistsError: The destination already exists.
        ValueError: The data contains non-finite numbers.
    """
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def validate_parameters(parameters, observation_count):
    """Resolve scientific options with the same profile rules as the CLI.

    Args:
        parameters (dict): Requested profile and scientific overrides.
        observation_count (int): Number of expression-matrix observations.

    Returns:
        dict: Validated options with shared defaults resolved.

    Raises:
        ValueError: An option is unsupported, conflicting or out of range.
    """
    return resolve_options(parameters, observation_count)


def normalize_lf(source, destination):
    """Stage an LF-normalized copy without changing source bytes or row order.

    Args:
        source (str or Path): Input file whose CRLF and lone CR become LF.
        destination (str or Path): New output file; no decoding is performed.

    Raises:
        FileExistsError: The destination already exists.
    """
    with Path(source).open("rb") as source_handle, Path(destination).open("xb") as output:
        pending = b""
        for block in iter(lambda: source_handle.read(1024 * 1024), b""):
            block = pending + block
            # A trailing CR may belong to a CRLF pair split across chunks.
            pending = b"\r" if block.endswith(b"\r") else b""
            if pending:
                block = block[:-1]
            output.write(block.replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
        output.write(pending.replace(b"\r", b"\n"))


def validate_mi_backend(backend, parameters):
    """Validate the MI backend independently of the scientific settings."""
    if backend not in ("cpu", "cuda"):
        raise ValueError("mi_backend must be cpu or cuda")
    if backend == "cuda" and (parameters["profile"] != "current" or
                              parameters["consensus_order"] != "consensus-first"):
        raise ValueError("CUDA requires the current consensus-first workflow")
    return backend


def collector_configuration(request, parameters, mi_backend):
    """Resolve and validate the operational settings bound to the collector."""
    enabled = request.get("in_memory_consensus")
    cuda_enabled = request.get("cuda_in_memory_consensus")
    write_raw = request.get("write_raw_graphs")
    verify = request.get("verify_raw_hashes", False)
    for name, value in (("in_memory_consensus", enabled), ("cuda_in_memory_consensus", cuda_enabled),
                        ("write_raw_graphs", write_raw), ("verify_raw_hashes", verify)):
        if value is not None and type(value) is not bool:
            raise ValueError(name + " must be a Boolean")
    if cuda_enabled and mi_backend != "cuda":
        raise ValueError("cuda_in_memory_consensus requires the CUDA backend")
    if enabled is None:
        enabled = cuda_enabled if cuda_enabled is not None else write_raw is False
    if cuda_enabled is not None and cuda_enabled != enabled:
        raise ValueError("Conflicting CUDA and in-memory consensus settings")
    if write_raw is not None and write_raw == enabled:
        raise ValueError("Conflicting raw-graph and in-memory consensus settings")

    cuda_batch_size = request.get("cuda_seeds_per_task")
    if cuda_batch_size is not None:
        if mi_backend != "cuda":
            raise ValueError("cuda_seeds_per_task requires the CUDA backend")
        integer(cuda_batch_size, "cuda_seeds_per_task")
    if not enabled:
        return {}
    if parameters["consensus_order"] != "consensus-first":
        raise ValueError("In-memory consensus requires consensus-first")
    if verify:
        raise ValueError("Raw-hash verification requires writing raw graphs")
    workers = integer(request.get("consensus_workers", 1), "consensus_workers")
    if mi_backend == "cuda" and workers != 1:
        raise ValueError("In-memory CUDA consensus requires one worker")
    workers = min(workers, parameters["bootstrap_num"])
    batch_size = (cuda_batch_size or 10) if mi_backend == "cuda" else workers
    config = {"in_memory_consensus": True, "consensus_workers": workers, "consensus_batch_size": batch_size}
    if mi_backend == "cuda":
        config.update(cuda_in_memory_consensus=True, cuda_seeds_per_task=batch_size)
    return config


def cuda_executable():
    """Locate the explicit CUDA build alongside the standard executable."""
    if sys.platform != "linux":
        raise ValueError("The CUDA workflow requires Linux or Ubuntu under WSL")
    binary = PACKAGE / "bin/sjaracne-cuda.exe"
    if not binary.is_file() or not os.access(str(binary), os.X_OK):
        raise ValueError("CUDA executable is missing. Run make -C SJARACNe cuda in the installed source checkout.")
    return binary


def check_cuda():
    """Probe the compiled CUDA executable and return its visible device description."""
    result = subprocess.run([str(cuda_executable()), "--cuda-check"],
                            capture_output=True, text=True, check=False)
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise ValueError("CUDA preflight failed: " + (detail or "device probe exited with status " + str(result.returncode)))
    lines = result.stdout.strip().splitlines()
    if len(lines) != 1:
        raise ValueError("CUDA preflight did not report a device description")
    return lines[0]


def runtime_fingerprint(config_dir=None, mi_backend="cpu"):
    """Fingerprint package code, native inference and selected calibration files.

    Args:
        config_dir (str or Path, optional): Native configuration directory.
            Defaults to the installed package's configuration directory.
        mi_backend (str): Validated inference backend, CPU or CUDA.

    Returns:
        dict: Hashes of package-root/bin Python sources, the native executable,
            the native thresholds, bundled workflow defaults and PCHIP model.
            Interpreter and dependency versions are not included.

    Raises:
        ValueError: The installed native executable is missing or lacks execute
            permission.
    """
    binary = PACKAGE / "bin/sjaracne.exe"
    if not binary.is_file() or not os.access(str(binary), os.X_OK):
        raise ValueError("Build the native executable in this installed SJARACNe package first")
    config = Path(config_dir) if config_dir is not None else PACKAGE / "config"
    paths = list(PACKAGE.glob("*.py")) + list((PACKAGE / "bin").glob("*.py"))
    fingerprint = {
        "python_runtime": {str(path.relative_to(PACKAGE)): sha256(path) for path in sorted(paths)},
        "native_sha256": sha256(binary),
        "config_sha256": {"config_threshold.txt": sha256(config / "config_threshold.txt")},
        "pchip_data_sha256": sha256(PACKAGE / "config/apmi_pchip.json"),
        "default_parameters_sha256": sha256(DEFAULT_PARAMETERS_FILE),
    }
    if mi_backend == "cuda":
        fingerprint["native_cuda_sha256"] = sha256(cuda_executable())
    return fingerprint


def prepare(request):
    """Validate inputs and write normalized files plus resolved task settings.

    Writes the QC report, ``expression.exp``, ``hubs.txt`` and
    ``parameters.json`` in the task's working directory. Settings bind the
    resolved scientific profile to runtime hashes and both original and staged
    input hashes; source inputs are not modified.

    Args:
        request (dict): Original ``exp_file`` and ``probe_file`` paths,
            ``parameters`` overrides and optional ``aracne_config_dir``.

    Raises:
        ValueError: Scientific options or the installed runtime are invalid.
        SystemExit: Shared input QC rejects the expression matrix or hub list.
        FileExistsError: A normalized input or settings output already exists.
    """
    expression, hubs = Path(request["exp_file"]), Path(request["probe_file"])
    with expression.open(encoding="utf-8-sig") as handle:
        observations = len(handle.readline().rstrip("\r\n").split("\t")) - 2
    parameters = validate_parameters(request["parameters"], observations)
    if "bootstrap_num" in request and integer(request["bootstrap_num"], "bootstrap_num") != parameters["bootstrap_num"]:
        raise ValueError("Scatter bootstrap_num differs from the scientific settings")
    mi_backend = validate_mi_backend(request.get("mi_backend", "cpu"), parameters)
    collector = collector_configuration(request, parameters, mi_backend)
    fingerprint = runtime_fingerprint(request.get("aracne_config_dir"), mi_backend)
    validate_inputs(str(expression), str(hubs), "hub_overlap_validation.txt")
    normalize_lf(expression, "expression.exp")
    normalize_lf(hubs, "hubs.txt")
    settings = {
        "schema": SCHEMA, "parameters": parameters, "observation_count": observations,
        "runtime": fingerprint, "mi_backend": mi_backend,
        "input_sha256": {"exp_file": sha256("expression.exp"), "probe_file": sha256("hubs.txt")},
        "original_input_sha256": {"exp_file": sha256(expression), "probe_file": sha256(hubs)},
    }
    settings.update(collector)
    write_json("parameters.json", settings)


def checked_settings(request):
    """Reject settings or localized inputs that differ from task preflight.

    Args:
        request (dict): ``settings`` JSON path, optional ``aracne_config_dir``
            and any staged ``exp_file``/``probe_file`` paths to verify.

    Returns:
        dict: Prepared settings after schema, runtime and supplied-input checks.

    Raises:
        ValueError: The schema is unsupported, the runtime/configuration has
            changed or a supplied input differs from its staged hash.
    """
    settings = read_json(request["settings"])
    if settings.get("schema") != SCHEMA:
        raise ValueError("Unsupported prepared parameter schema")
    mi_backend = validate_mi_backend(settings.get("mi_backend", "cpu"), settings["parameters"])
    if settings["runtime"] != runtime_fingerprint(request.get("aracne_config_dir"), mi_backend):
        raise ValueError("SJARACNe runtime/configuration differs from the preflight task")
    for key in ("exp_file", "probe_file"):
        if key in request and sha256(request[key]) != settings["input_sha256"][key]:
            raise ValueError("Prepared input changed: " + key)
    return settings


def adjacency_name(seed):
    """Return the shared adjacency filename for a positive integer seed.

    Args:
        seed (int): Native random seed, also used as the reconstruction index.

    Returns:
        str: ``TF_run_NNN.adj`` filename, padded to at least three digits.

    Raises:
        ValueError: The seed is outside the shared integer range.
    """
    return "TF_run_{:03d}.adj".format(integer(seed, "seed"))


def native_command(request, parameters, mi_backend="cpu", *, collector=None):
    """Build literal native argv from resolved options and a bounded seed.

    The same hub file supplies reconstruction sources (``-s``) and regulator
    annotations (``-l``). Explicit seed and output naming bind each scattered
    task to its reconstruction index; argv uses resolved profile settings,
    without shell interpolation.

    Args:
        request (dict): Staged input paths, ``seed`` and optional native config.
        parameters (dict): Scientific options resolved during preflight.
        mi_backend (str): Inference backend bound to the prepared settings.
        collector (dict or None): In-memory execution settings.

    Returns:
        list: Native executable and arguments for one reconstruction.

    Raises:
        ValueError: The seed is not within ``1..bootstrap_num``.
    """
    seed = integer(request["seed"], "seed", maximum=parameters["bootstrap_num"])
    config = request.get("aracne_config_dir") or str(PACKAGE / "config")
    mi_backend = validate_mi_backend(mi_backend, parameters)
    if collector and seed != 1:
        raise ValueError("In-memory consensus requires a seed range starting at one")
    binary = cuda_executable() if mi_backend == "cuda" else PACKAGE / "bin/sjaracne.exe"
    output = "consensus.adj" if collector else adjacency_name(seed)
    command = [str(binary),
               "-i", request["exp_file"], "-l", request["probe_file"], "-s", request["probe_file"],
               "-p", str(parameters["p_value_bootstrap"]), "-a", "adaptive_partitioning", "-H", config,
               "-N", str(parameters["depth"]), "-o", output, "-S", str(seed)]
    if mi_backend == "cuda":
        command += ["--mi-backend", "cuda"]
    if parameters["sampling_method"] == "with-replacement":
        command += ["-r", "1"]
    else:
        command += ["-u", parameters["subsample_spec"]]
    if parameters["apmi_null_model"] == "pchip":
        command += ["-M", "pchip"]
    if collector:
        command += ["--consensus-seed-count", str(parameters["bootstrap_num"]),
                    "--consensus-batch-size", str(collector["consensus_batch_size"]),
                    "--consensus-workers", str(collector["consensus_workers"]),
                    "--min-recurrence", str(parameters["min_recurrence"])]
        return command + native_dpi_arguments(parameters)
    if parameters["consensus_order"] == "consensus-first":
        command += ["--raw-mi"]
        return command
    return command + native_dpi_arguments(parameters)


def native_dpi_arguments(parameters):
    """Keep final DPI options identical across both native consensus paths."""
    if parameters["dynamic_dpi"]:
        arguments = ["--dynamic-dpi"]
        for name, flag in (("dpi_href", "--dpi-href"), ("dpi_slope", "--dpi-slope"), ("dpi_max", "--dpi-max"),
                           ("dpi_offset", "--dpi-offset")):
            if name in parameters:
                arguments += [flag, str(parameters[name])]
        return arguments
    return ["-e", str(parameters["tolerance"])]


def inference_provenance(seed, command, returncode, settings, settings_digest, stdout_path, *, collected_edges=None):
    """Build a producer receipt from the executed command and its seed log."""
    mi_backend = settings.get("mi_backend", "cpu")
    provenance = {"seed": seed, "argv": command, "returncode": returncode,
                  "runtime": settings["runtime"], "input_sha256": settings["input_sha256"],
                  "prepared_settings_sha256": settings_digest, "mi_backend": mi_backend}
    if mi_backend == "cuda":
        with stdout_path.open(encoding="utf-8", errors="replace") as stdout:
            devices = [line[len(CUDA_DEVICE_PREFIX):].strip() for line in stdout if line.startswith(CUDA_DEVICE_PREFIX)]
        if len(devices) == 1 and devices[0]:
            provenance.update(cuda_device=devices[0], cuda_configuration=CUDA_CONFIGURATION)
        elif returncode == 0:
            provenance["error"] = "CUDA inference did not report its device"
    if returncode == 0 and "error" not in provenance:
        if collected_edges is None:
            output = Path(adjacency_name(seed))
            provenance["adjacency_sha256"] = sha256(output)
            provenance["adjacency_size_bytes"] = output.stat().st_size
        else:
            provenance.update(in_memory_consensus=True, collected_edges=collected_edges)
            if mi_backend == "cuda":
                provenance["cuda_in_memory_consensus"] = True
    return provenance


def infer(request):
    """Run one seeded reconstruction and retain native logs and provenance.

    Creates the adjacency, ``native.stdout.txt``, ``native.stderr.txt`` and
    ``run_provenance.json`` in the task directory. After the native process
    returns, provenance records argv, exit status and settings/runtime/input
    hashes; successful output also receives an adjacency hash and byte count.

    Args:
        request (dict): Prepared settings and input paths, ``seed`` and optional
            ``aracne_config_dir``.

    Raises:
        ValueError: Preflight checks fail, the seed is invalid or the adjacency
            destination already exists.
        FileExistsError: A native log or provenance file already exists.
        RuntimeError: Native inference returns a nonzero exit status.
    """
    settings = checked_settings(request)
    mi_backend = settings.get("mi_backend", "cpu")
    command = native_command(request, settings["parameters"], mi_backend)
    output = Path(adjacency_name(request["seed"]))
    if output.exists():
        raise ValueError("Refusing to overwrite an adjacency file: " + str(output))
    stdout_path = Path("native.stdout.txt")
    with stdout_path.open("x") as stdout, Path("native.stderr.txt").open("x") as stderr:
        result = subprocess.run(command, stdout=stdout, stderr=stderr, check=False)
    provenance = inference_provenance(request["seed"], command, result.returncode, settings,
                                     sha256(request["settings"]), stdout_path)
    write_json("run_provenance.json", provenance)
    if result.returncode:
        print(Path("native.stderr.txt").read_text(), file=sys.stderr)
        raise RuntimeError("Native inference failed; see native.stdout.txt/native.stderr.txt")
    if "error" in provenance:
        raise RuntimeError(provenance["error"])


def split_batch_stdout(path, seeds, *, require_markers=False):
    """Return the native stdout lines for each requested seed in batch order."""
    with path.open(encoding="utf-8", errors="replace") as handle:
        if len(seeds) == 1 and not require_markers:
            return {seeds[0]: list(handle)}
        logs = {}
        current = None
        for line in handle:
            if line.startswith(CUDA_BATCH_SEED_PREFIX):
                seed_index = len(logs)
                if (seed_index >= len(seeds)
                        or line.strip() != CUDA_BATCH_SEED_PREFIX + str(seeds[seed_index])):
                    raise RuntimeError("Native batch reported unexpected seed markers")
                current = logs[seeds[seed_index]] = []
            if current is not None:
                current.append(line)
    if len(logs) != len(seeds):
        raise RuntimeError("Native batch did not report every requested seed")
    return logs


def infer_batch(request):
    """Run contiguous CUDA seeds in one native process and publish seed receipts."""
    settings = checked_settings(request)
    if settings.get("mi_backend") != "cuda":
        raise ValueError("Batched inference requires the CUDA backend")
    parameters = settings["parameters"]
    first_seed = integer(request["first_seed"], "first_seed", maximum=parameters["bootstrap_num"])
    seed_count = integer(request["seed_count"], "seed_count", maximum=parameters["bootstrap_num"] - first_seed + 1)
    seeds = range(first_seed, first_seed + seed_count)
    command = native_command(dict(request, seed=first_seed), parameters, "cuda")
    if seed_count > 1:
        command += ["--cuda-seed-count", str(seed_count)]
    adjacencies = [Path(adjacency_name(seed)) for seed in seeds]
    for path in adjacencies:
        if path.exists() or path.is_symlink():
            raise ValueError("Refusing to overwrite an adjacency file: " + str(path))

    batch_stdout = Path("native.batch.stdout.txt")
    batch_stderr = Path("native.batch.stderr.txt")
    with batch_stdout.open("x") as stdout, batch_stderr.open("x") as stderr:
        result = subprocess.run(command, stdout=stdout, stderr=stderr, check=False)
    if result.returncode:
        print(batch_stderr.read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
        raise RuntimeError("Native CUDA batch failed; see native.batch.stdout.txt/native.batch.stderr.txt")

    logs = split_batch_stdout(batch_stdout, seeds)
    settings_digest = sha256(request["settings"])
    batch = {"first_seed": first_seed, "seed_count": seed_count}
    receipts, seed_stdout, seed_stderr = [], [], []
    stderr = batch_stderr.read_text(encoding="utf-8", errors="replace")
    for seed in seeds:
        stdout_path = Path(f"native.{seed:03d}.stdout.txt")
        stderr_path = Path(f"native.{seed:03d}.stderr.txt")
        with stdout_path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.writelines(logs[seed])
        # Stderr is shared by the entire native invocation.
        with stderr_path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(stderr)
        provenance = inference_provenance(seed, command, result.returncode, settings, settings_digest, stdout_path)
        if "error" in provenance:
            raise RuntimeError(provenance["error"] + f" for seed {seed}")
        provenance["cuda_batch"] = batch
        receipts.append((Path(f"run_{seed:03d}_provenance.json"), provenance))
        seed_stdout.append(stdout_path)
        seed_stderr.append(stderr_path)

    for path, provenance in receipts:
        write_json(path, provenance)
    # Pass explicit numeric seed order to WDL, including when the filenames
    # cross a decimal digit boundary.
    for filename, paths in (("adjacencies.txt", adjacencies),
                            ("run_provenance.txt", [path for path, _ in receipts]),
                            ("native_stdout.txt", seed_stdout), ("native_stderr.txt", seed_stderr)):
        with Path(filename).open("x", encoding="utf-8", newline="\n") as handle:
            handle.writelines(f"{path}\n" for path in paths)


def collector_events(logs, batch_size):
    """Validate the per-seed fold and the logical batch checkpoints in order."""
    counts = {}
    checkpoints = []
    for seed, lines in logs.items():
        events = [line.strip() for line in lines if line.startswith(COLLECTOR_PREFIX)]
        completed = COLLECTOR_SEED.fullmatch(events[0]) if events else None
        if completed is None or int(completed[1]) != seed:
            raise RuntimeError("Native collector did not report a fold for seed {}".format(seed))
        counts[seed] = int(completed[2])
        expected = []
        if seed % batch_size == 0 or seed == len(logs):
            expected.append(COLLECTOR_PREFIX + "checkpoint=" + str(seed))
            checkpoints.append(seed)
        if events[1:] != expected:
            raise RuntimeError("Native collector reported unexpected checkpoint events for seed {}".format(seed))
    return counts, checkpoints


def write_collector_receipts(logs, stderr, counts, batch_size, command, settings, settings_digest):
    """Publish seed logs and receipts for confirmed in-memory folds."""
    cuda = settings.get("mi_backend") == "cuda"
    batch_key = "cuda_batch" if cuda else "collector_batch"
    receipts, seed_stdout, seed_stderr, resamples = [], [], [], []
    for seed, lines in logs.items():
        stdout_path = Path(f"native.{seed:03d}.stdout.txt")
        stderr_path = Path(f"native.{seed:03d}.stderr.txt")
        receipt_path = Path(f"run_{seed:03d}_provenance.json")
        with stdout_path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.writelines(lines)
        with stderr_path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(stderr)
        receipt = inference_provenance(seed, command, 0, settings, settings_digest, stdout_path,
                                       collected_edges=counts[seed])
        if "error" in receipt:
            raise RuntimeError(receipt["error"] + f" for seed {seed}")
        first = (seed - 1) // batch_size * batch_size + 1
        batch = {"first_seed": first, "seed_count": min(batch_size, len(logs) - first + 1)}
        receipt[batch_key] = batch
        receipts.append((receipt_path, receipt))
        seed_stdout.append(stdout_path)
        seed_stderr.append(stderr_path)
        resample = {"seed": seed, "collected_edges": counts[seed], batch_key: batch}
        if cuda:
            resample["cuda_device"] = receipt["cuda_device"]
        resamples.append(resample)

    for path, receipt in receipts:
        write_json(path, receipt)
    for filename, paths in (("run_provenance.txt", [path for path, _ in receipts]),
                            ("native_stdout.txt", seed_stdout), ("native_stderr.txt", seed_stderr)):
        with Path(filename).open("x", encoding="utf-8", newline="\n") as handle:
            handle.writelines(f"{path}\n" for path in paths)
    return resamples


def run_native_consensus(command, provenance):
    """Capture native diagnostics and bind their result to the task receipt."""
    provenance["argv"] = command
    with Path("consensus.native.stdout.txt").open("x", encoding="utf-8") as stdout, \
            Path("consensus.native.stderr.txt").open("x", encoding="utf-8") as stderr:
        result = subprocess.run(command, stdout=stdout, stderr=stderr, check=False)
    provenance["returncode"] = result.returncode
    if result.returncode:
        write_json("consensus_provenance.json", provenance)
        raise RuntimeError("Native consensus/DPI failed; see consensus.native.stdout.txt/consensus.native.stderr.txt")


def write_consensus_completion(provenance):
    """Fingerprint all four published network and parameter files."""
    provenance["output_sha256"] = {name: sha256(Path("results") / name) for name in (
        "consensus_network_3col_.txt", "consensus_network_ncol_.txt", "bootstrap_info_.txt", "parameter_info_.txt")}
    write_json("consensus_provenance.json", provenance)


def in_memory_consensus(request, settings, settings_digest, collector):
    """Use one native process to reconstruct, fold and prune all seeds."""
    if request["adjacencies"] or request["run_provenance"]:
        raise ValueError("In-memory consensus takes no raw adjacency files or producer receipts")
    batch_size = collector["consensus_batch_size"]
    parameters = settings["parameters"]
    mi_backend = settings.get("mi_backend", "cpu")
    command = native_command(dict(request, seed=1), parameters, mi_backend, collector=collector)
    provenance = {"schema": "sjaracne-consensus-v1", "runtime": settings["runtime"], "mi_backend": mi_backend,
                  "parameters": parameters, "prepared_settings_sha256": settings_digest,
                  "input_sha256": settings["input_sha256"], "adjacencies": [], **collector,
                  "raw_hash_verification": {"requested": False, "performed": False, "method": "not-applicable"}}
    run_native_consensus(command, provenance)
    stdout_path = Path("consensus.native.stdout.txt")
    stderr = Path("consensus.native.stderr.txt").read_text(encoding="utf-8", errors="replace")
    logs = split_batch_stdout(stdout_path, range(1, parameters["bootstrap_num"] + 1), require_markers=True)
    counts, checkpoints = collector_events(logs, batch_size)
    provenance["collector_checkpoints"] = checkpoints
    provenance["collected_resamples"] = write_collector_receipts(
        logs, stderr, counts, batch_size, command, settings, settings_digest)
    network = export_native_consensus("consensus.adj", "results", parameters)
    provenance["native_adjacency_sha256"] = sha256("consensus.adj")
    module = importlib.import_module("SJARACNe.bin.create_consensus_network")
    module.create_enhanced_consensus_network(request["exp_file"], network, "results", preserve_mi=True)
    write_consensus_completion(provenance)


def consensus(request):
    """Verify reconstruction provenance before staging shared consensus inputs.

    File-based runs require one adjacency/provenance pair per seed, ordered from 1 through
    ``bootstrap_num``. Producer hashes are retained as reported; raw file bytes
    are rehashed only when the operational ``verify_raw_hashes`` Boolean is true
    (default false). Seed/settings/runtime/input checks remain unconditional.
    Consensus-first passes the existing localized files to
    the native accumulator and DPI in one invocation. DPI-first retains the
    historical Python selector. Only final networks are enhanced from the full
    expression matrix. The in-memory collector folds seeds without raw
    adjacency files. Successful completion hashes all four retained outputs.

    Args:
        request (dict): Prepared ``settings``, staged ``exp_file``, ordered
            ``adjacencies`` and ``run_provenance`` lists, optional config, and
            optional ``verify_raw_hashes`` (bool, default false). This integrity
            policy is independent of the scientific parameters.

    Raises:
        ValueError: Settings/input checks fail, the reconstruction count is
            wrong or an adjacency does not match its successful provenance.
        FileExistsError: The adjacency staging directory already exists.
    """
    verify_raw_hashes = request.get("verify_raw_hashes", False)
    if type(verify_raw_hashes) is not bool:
        raise ValueError("verify_raw_hashes must be a Boolean")
    settings = checked_settings(request)
    parameters = settings["parameters"]
    mi_backend = settings.get("mi_backend", "cpu")
    collector = collector_configuration(request, parameters, mi_backend)
    if collector != collector_configuration(settings, parameters, mi_backend):
        raise ValueError("In-memory consensus execution settings differ from the prepared settings")
    settings_sha256 = sha256(request["settings"])
    if collector:
        in_memory_consensus(request, settings, settings_sha256, collector)
        return
    adjacencies, provenance_files = request["adjacencies"], request["run_provenance"]
    n = parameters["bootstrap_num"]
    if len(adjacencies) != n or len(provenance_files) != n:
        raise ValueError("Expected exactly bootstrap_num adjacencies and provenance records")
    # Check producer identity without a second full raw-data pass by default.
    # A reported digest is not proof of the current bytes unless rehashing is
    # explicitly enabled. Record that distinction in the completion receipt.
    validated_adjacencies = []
    raw_snapshots = []
    for seed, (adjacency, record) in enumerate(zip(adjacencies, provenance_files), 1):
        provenance = read_json(record)
        path = Path(adjacency)
        digest = provenance.get("adjacency_sha256")
        if (path.name != adjacency_name(seed) or provenance.get("seed") != seed
                or provenance.get("returncode") != 0 or provenance.get("runtime") != settings["runtime"]
                or provenance.get("input_sha256") != settings["input_sha256"]
                or provenance.get("prepared_settings_sha256") != settings_sha256
                or provenance.get("mi_backend", "cpu") != mi_backend
                or not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
                or not path.is_file()):
            raise ValueError("Mismatched adjacency/provenance for seed {}".format(seed))
        if mi_backend == "cuda" and (not isinstance(provenance.get("cuda_device"), str)
                                      or not provenance["cuda_device"].strip()
                                      or provenance.get("cuda_configuration") != CUDA_CONFIGURATION):
            raise ValueError("Missing or inconsistent CUDA provenance for seed {}".format(seed))
        info = path.stat()
        # Older producer receipts omitted the size. Keep them compatible while
        # enforcing the cheap byte-count check whenever a producer supplies it.
        if "adjacency_size_bytes" in provenance:
            size = provenance["adjacency_size_bytes"]
            if type(size) is not int or size != info.st_size:
                raise ValueError("Mismatched adjacency/provenance for seed {}: byte count differs".format(seed))
        if verify_raw_hashes and digest != sha256(path):
            raise ValueError("Mismatched adjacency/provenance for seed {}".format(seed))
        raw_snapshots.append((path, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)))
        validated_adjacencies.append({"seed": seed, "sha256": digest,
                                      "content_verified": verify_raw_hashes,
                                      "size_bytes": info.st_size})
        if mi_backend == "cuda":
            validated_adjacencies[-1]["cuda_device"] = provenance["cuda_device"]
    def check_raw_unchanged():
        # This catches ordinary replacement/truncation, not same-metadata
        # content changes; only opt-in SHA verification checks file contents.
        for path, before in raw_snapshots:
            info = path.stat()
            if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != before:
                raise ValueError("Adjacency changed during consensus: " + str(path))
    check_raw_unchanged()
    module = importlib.import_module("SJARACNe.bin.create_consensus_network")
    native_order = parameters["consensus_order"] == "consensus-first"
    provenance = {"schema": "sjaracne-consensus-v1", "runtime": settings["runtime"], "mi_backend": mi_backend,
                  "parameters": parameters, "prepared_settings_sha256": settings_sha256,
                  "input_sha256": settings["input_sha256"],
                  "adjacencies": validated_adjacencies, "returncode": 0,
                  "raw_hash_verification": {"requested": verify_raw_hashes,
                      "performed": verify_raw_hashes,
                      "method": "sha256" if verify_raw_hashes else "not-reverified"}}
    if native_order:
        command = native_consensus_command(request, parameters)
        run_native_consensus(command, provenance)
        check_raw_unchanged()
        network = export_native_consensus("consensus.adj", "results", parameters)
        provenance["native_adjacency_sha256"] = sha256("consensus.adj")
    else:
        staging = Path("adjacencies")
        staging.mkdir(exist_ok=False)
        for seed, adjacency in enumerate(adjacencies, 1):
            shutil.copyfile(adjacency, staging / adjacency_name(seed))
        selection = ({"min_recurrence": parameters["min_recurrence"]}
                     if parameters["p_value_consensus"] is None
                     else {"p_value": parameters["p_value_consensus"]})
        network = module.create_consensus_network(str(staging), out_dir="results", **selection)
        check_raw_unchanged()
        for name in ("consensus.native.stdout.txt", "consensus.native.stderr.txt"):
            Path(name).touch(exist_ok=False)
    if native_order:
        module.create_enhanced_consensus_network(request["exp_file"], network, "results", preserve_mi=True)
    else:
        module.create_enhanced_consensus_network(request["exp_file"], network, "results")
    check_raw_unchanged()
    write_consensus_completion(provenance)


def native_consensus_command(request, parameters):
    """Write a path-only manifest and build one native consensus/DPI invocation.

    The manifest preserves seed order and refers to already localized files;
    neither raw adjacencies nor candidate mean weights are copied or serialized.

    Args:
        request (dict): Localized expression, hubs, adjacency paths and config.
        parameters (dict): Resolved recurrence and DPI settings.

    Returns:
        list[str]: Literal native argv for consensus followed by DPI.

    Raises:
        ValueError: An adjacency path contains a line break.
        FileExistsError: The manifest already exists.
    """
    manifest = Path("consensus_inputs.txt")
    with manifest.open("x", encoding="utf-8", newline="\n") as output:
        for path in request["adjacencies"]:
            path = str(Path(path).resolve())
            if "\n" in path or "\r" in path:
                raise ValueError("Adjacency paths must not contain line breaks")
            output.write(path + "\n")
    config = request.get("aracne_config_dir") or str(PACKAGE / "config")
    command = [str(PACKAGE / "bin/sjaracne.exe"), "--consensus-inputs", str(manifest.resolve()),
               "--min-recurrence", str(parameters["min_recurrence"]),
               "-i", request["exp_file"], "-s", request["probe_file"], "-l", request["probe_file"],
               "-H", config, "-N", str(parameters["depth"]), "-o", "consensus.adj"]
    return command + native_dpi_arguments(parameters)


def export_native_consensus(adjacency, output_dir, parameters):
    """Stream the final pruned adjacency into the retained three-column format.

    Only the final graph is converted. Native headers remain intact in
    parameter_info_.txt, including recurrence and resolved tolerance metadata.

    Args:
        adjacency (str or Path): Completed native consensus/DPI output.
        output_dir (str or Path): New directory for retained output filenames.
        parameters (dict): Requested run count and minimum recurrence.

    Returns:
        Path: Final three-column network for expression-based enhancement.

    Raises:
        ValueError: Native rows or completion counters are inconsistent.
        FileExistsError: The output directory already exists.
    """
    directory = Path(output_dir)
    directory.mkdir(exist_ok=False)
    network = directory / "consensus_network_3col_.txt"
    headers = []
    edges = 0
    with Path(adjacency).open(encoding="utf-8") as source, network.open("x", encoding="utf-8", newline="\n") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(("source", "target", "MI"))
        seen_sources = set()
        for line in source:
            if line.startswith(">"):
                if seen_sources:
                    raise ValueError("Native consensus header follows a data row")
                headers.append(line)
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) % 2 != 1 or fields[0] in seen_sources:
                raise ValueError("Malformed native consensus row")
            seen_sources.add(fields[0])
            targets = set()
            for index in range(1, len(fields), 2):
                target, weight = fields[index:index + 2]
                value = float(weight)
                if target == fields[0] or target in targets or not math.isfinite(value) or value < 0:
                    raise ValueError("Malformed native consensus edge")
                targets.add(target)
                writer.writerow((fields[0], target, weight))
                edges += 1
    def counter(name):
        prefix = ">  " + name + " "
        values = [line[len(prefix):].strip() for line in headers if line.startswith(prefix)]
        if len(values) != 1:
            raise ValueError("Missing or duplicate native consensus metadata: " + name)
        return int(values[0])
    if (counter("Consensus input runs B") != parameters["bootstrap_num"]
            or counter("Consensus minimum recurrence K") != parameters["min_recurrence"]
            or counter("Consensus final edges") != edges
            or counter("Consensus source rows H") != len(seen_sources)):
        raise ValueError("Native consensus metadata differs from the final graph or requested settings")
    with (directory / "parameter_info_.txt").open("x", encoding="utf-8", newline="\n") as output:
        output.writelines(headers)
        output.write(">  Workflow consensus order consensus-first\n")
        output.write(">  Final stage input already-thresholded mean MI; no MI rethresholding\n")
        output.write(">  Raw inference workflow options JSON " + json.dumps(parameters, sort_keys=True, allow_nan=False) + "\n")
        output.write(">  Source: sjaracne2\n")
    with (directory / "bootstrap_info_.txt").open("x", encoding="utf-8", newline="\n") as output:
        output.write("Consensus selection: minimum recurrence before DPI\n")
        output.write("Bootstrap networks: {}\nMinimum recurrence: {}\n".format(
            parameters["bootstrap_num"], parameters["min_recurrence"]))
        output.write("MI aggregation: supporting-run arithmetic mean\n")
        for line in headers:
            if line.startswith(">  Consensus ") and not line.startswith(">  Consensus input manifest "):
                output.write(line)
    return network



def main():
    """Dispatch an engine-localized JSON request to one WDL task stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "infer", "infer-batch", "consensus"))
    parser.add_argument("request", help="Engine-localized JSON request file")
    args = parser.parse_args()
    {"prepare": prepare, "infer": infer, "infer-batch": infer_batch, "consensus": consensus}[args.stage](read_json(args.request))


if __name__ == "__main__":
    main()
