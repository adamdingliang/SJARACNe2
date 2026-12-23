"""Tiny real regressions for the new default engine and historical profile.

Unlike optional developer tests, these fail for a missing Sprocket/runtime.
The complete small runner and CI explicitly provision and pin that dependency.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import unquote, urlparse

from native_test_support import find_native_executable
from test_sjaracne_acceptance import write_multihub_dpi_inputs


ROOT = Path(__file__).resolve().parents[1]
FINAL_FILES = (
    "consensus_network_3col_.txt", "consensus_network_ncol_.txt",
    "bootstrap_info_.txt", "parameter_info_.txt",
)
PATH_HEADER = re.compile(
    r"^(>\s+(?:Input file\s+|Subnetwork file\s+|Output network:\s+|Consensus input manifest\s+)).*$")


def header(text, name):
    match = re.search(r"^>\s+" + re.escape(name) + r"\s+([^\r\n]+)$", text, re.M)
    if match is None:
        raise AssertionError("Missing native metadata: " + name)
    return match.group(1).strip()


def normalized_parameters(path):
    return "\n".join(PATH_HEADER.sub(r"\1<localized-path>", line)
                     for line in path.read_text(encoding="utf-8").splitlines()
                     if not line.startswith(">  Consensus input manifest "))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestDefaultWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not sys.platform.startswith("linux"):
            raise RuntimeError("Real default-engine regression requires Linux/WSL, not a skipped test")
        cls.native = find_native_executable()
        if cls.native is None:
            raise RuntimeError("Build the native executable before the default-engine regression")
        configured = os.environ.get("SJARACNE_TEST_SPROCKET")
        found = configured if configured is not None else shutil.which("sprocket")
        if not found or not Path(found).is_file() or not os.access(found, os.X_OK):
            raise RuntimeError("Sprocket 0.32.0 is required; set SJARACNE_TEST_SPROCKET or PATH")
        cls.sprocket = str(Path(found).resolve())
        version = subprocess.check_output([cls.sprocket, "--version"], text=True)
        if not re.search(r"^sprocket v?0\.32\.0(?:\s|$)", version):
            raise RuntimeError("Default-engine tests pin Sprocket 0.32.0: " + version.strip())
        cls.env = os.environ.copy()
        cls.env.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        cls.env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent),
                                          str(ROOT / "SJARACNe/bin"), cls.env.get("PATH", "")))

    def run_cli(self, folder, expression, hubs, *options, engine=None, bootstrap_num=20):
        output = folder / "output"
        command = [sys.executable, "-m", "SJARACNe.sjaracne", "local",
                   "-e", str(expression), "-g", str(hubs), "-n", str(bootstrap_num),
                   "-o", str(output), "-tmp", str(folder / "scratch")]
        if engine is not None:
            command += ["--engine", engine]
        if engine in (None, "sprocket"):
            # Tiny-fixture resource overrides leave scientific defaults unchanged.
            command += ["--sprocket", self.sprocket, "--jobs", "2", "--memory", "2 GiB",
                        "--prepare-memory", "1 GiB", "--inference-memory", "1 GiB",
                        "--consensus-memory", "1 GiB"]
        command += list(options)
        process = subprocess.run(command, cwd=ROOT, env=self.env, capture_output=True, text=True)
        return process, output

    def successful_run(self, folder, expression, hubs, *options, engine=None, bootstrap_num=20):
        process, output = self.run_cli(folder, expression, hubs, *options, engine=engine,
                                       bootstrap_num=bootstrap_num)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        manifest_path = output / "sjaracne_run.json"
        self.assertTrue(manifest_path.is_file(), process.stdout + process.stderr)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["state"], "complete", manifest)
        self.assertEqual(manifest["engine"], "sprocket" if engine is None else engine)
        for name in FINAL_FILES:
            self.assertTrue((output / name).is_file(), name)
        if manifest["engine"] == "sprocket":
            engine_root = Path(manifest["engine_output_dir"]).resolve()
            outputs_path = Path(manifest["engine_outputs_json"]).resolve()
            self.assertTrue(outputs_path.is_file())
            self.assertIn(engine_root, outputs_path.parents)
            self.assertEqual(outputs_path.parent.parent.name, "SJARACNe")
            self.assertNotEqual(outputs_path.parent.name, "_latest")
            outputs = json.loads(outputs_path.read_text(encoding="utf-8"))
            for name, key in (("consensus_network_3col_.txt", "consensus_network"),
                              ("consensus_network_ncol_.txt", "out_dir"),
                              ("bootstrap_info_.txt", "bootstrap_info"),
                              ("parameter_info_.txt", "parameter_info")):
                self.assertEqual((output / name).read_bytes(),
                                 Path(outputs["SJARACNe." + key]).read_bytes())
        else:
            outputs = None
        return output, manifest, outputs

    def test_default_tf_and_sig_use_sprocket_with_bulk_parameters(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = root / "input files"
            fixture.mkdir()
            expression, hubs = write_multihub_dpi_inputs(fixture)
            original_hashes = (sha256(expression), sha256(hubs))
            probability, k, offset = 0.001, 15, 0.05
            for network in ("TF", "SIG"):
                with self.subTest(network=network):
                    output, manifest, outputs = self.successful_run(
                        root / (network + " with spaces"), expression, hubs, "--network-type", network)
                    options = manifest["scientific_options"]
                    self.assertEqual(options["profile"], "current")
                    self.assertEqual(options["data_type"], "bulk")
                    self.assertEqual(options["network_type"], network)
                    self.assertEqual(options["apmi_null_model"], "pchip")
                    self.assertEqual(options["p_value_bootstrap"], probability)
                    self.assertIs(options["dynamic_dpi"], True)
                    self.assertEqual(options["sampling_method"], "without-replacement")
                    self.assertEqual(options["subsample_spec"], "80%")
                    self.assertEqual(options["depth"], 40)
                    self.assertEqual(options["consensus_order"], "consensus-first")
                    self.assertEqual(options["dpi_offset"], offset)
                    self.assertEqual(options["min_recurrence"], k)
                    self.assertIsNone(options["p_value_consensus"])
                    self.assertIs(manifest["in_memory_consensus"], True)
                    self.assertEqual(manifest["consensus_workers"], 2)
                    self.assertEqual(outputs["SJARACNe.adjacencies"], [])
                    self.assertFalse(list(Path(manifest["engine_output_dir"]).rglob("TF_run_*.adj")))
                    records = [Path(value) for value in outputs["SJARACNe.run_provenance"]]
                    self.assertEqual(len(records), 20)
                    for seed, record in enumerate(records, 1):
                        provenance = json.loads(record.read_text(encoding="utf-8"))
                        argv = provenance["argv"]
                        self.assertEqual(provenance["seed"], seed)
                        self.assertNotIn("adjacency_sha256", provenance)
                        self.assertGreaterEqual(provenance["collected_edges"], 0)
                        self.assertEqual(argv[argv.index("-M") + 1], "pchip")
                        self.assertEqual(argv[argv.index("-u") + 1], "80%")
                        self.assertNotIn("--raw-mi", argv)
                        self.assertNotIn("-r", argv)
                    metadata = (output / "bootstrap_info_.txt").read_text(encoding="utf-8")
                    self.assertIn("Consensus selection: minimum recurrence before DPI\n", metadata)
                    parameters_text = (output / "parameter_info_.txt").read_text(encoding="utf-8")
                    self.assertEqual(float(header(parameters_text, "DPI epsilon binary64")), offset)
                    self.assertEqual(int(header(parameters_text, "Consensus minimum recurrence K")), k)
                    self.assertEqual(header(parameters_text, "DPI H_ref"), "479")
                    self.assertEqual(header(parameters_text, "Consensus source rows H"), "3")
                    self.assertEqual(header(parameters_text, "Consensus input runs B"), "20")
                    self.assertIn("Bootstrap networks: 20\n", metadata)
                    self.assertIn(f"Minimum recurrence: {k}\n", metadata)
                    self.assertGreater(len((output / "consensus_network_ncol_.txt").read_bytes().splitlines()), 1)
            self.assertEqual((sha256(expression), sha256(hubs)), original_hashes)

    def test_metacell_profiles_reach_native_consensus(self):
        defaults_file = ROOT / "SJARACNe/config/default_parameters.json"
        defaults = json.loads(defaults_file.read_text(encoding="utf-8"))["metacell"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expression, hubs = write_multihub_dpi_inputs(root)
            for network in ("TF", "SIG"):
                with self.subTest(network=network):
                    output, manifest, outputs = self.successful_run(
                        root / network, expression, hubs, "--network-type", network,
                        "--data-type", "metacell", "--no-network-qc", bootstrap_num=10)
                    self.assertEqual(manifest["scientific_options"]["data_type"], "metacell")
                    self.assertEqual(manifest["runtime"]["default_parameters_sha256"], sha256(defaults_file))
                    settings = defaults[network]
                    for name in ("p_value_bootstrap", "min_recurrence", "dpi_offset"):
                        self.assertEqual(manifest["scientific_options"][name], settings[name])
                    self.assertEqual(outputs["SJARACNe.adjacencies"], [])
                    info = (output / "bootstrap_info_.txt").read_text(encoding="utf-8")
                    self.assertIn("Minimum recurrence: 10\n", info)
                    params = (output / "parameter_info_.txt").read_text(encoding="utf-8")
                    self.assertEqual(float(header(params, "DPI epsilon binary64")), settings["dpi_offset"])

    def test_legacy_profile_restores_replacement_affine_strict_and_probability_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expression, hubs = write_multihub_dpi_inputs(root)
            wdl_output, manifest, outputs = self.successful_run(
                root / "wdl", expression, hubs, "--profile", "legacy", bootstrap_num=6)
            options = manifest["scientific_options"]
            self.assertEqual(options["profile"], "legacy")
            self.assertEqual(options["sampling_method"], "with-replacement")
            self.assertIsNone(options["subsample_spec"])
            self.assertEqual(options["apmi_null_model"], "affine")
            self.assertEqual(options["p_value_bootstrap"], 1e-7)
            self.assertIs(options["dynamic_dpi"], False)
            self.assertEqual(options["tolerance"], 0)
            self.assertEqual(options["p_value_consensus"], 1e-5)
            self.assertIsNone(options["min_recurrence"])
            expected_cutoff = (1.062 - math.log(1e-7)) / (48.7 + 0.634 * 100)
            for adjacency, record in zip(outputs["SJARACNe.adjacencies"], outputs["SJARACNe.run_provenance"]):
                text = Path(adjacency).read_text(encoding="utf-8")
                argv = json.loads(Path(record).read_text(encoding="utf-8"))["argv"]
                self.assertEqual(argv[argv.index("-r") + 1], "1")
                self.assertEqual(float(argv[argv.index("-e") + 1]), 0)
                self.assertEqual(argv[argv.index("-N") + 1], "40")
                for flag in ("-u", "-M", "--dynamic-dpi"):
                    self.assertNotIn(flag, argv)
                self.assertEqual(header(text, "Sampling method"), "legacy bootstrap with replacement")
                self.assertEqual(header(text, "Resample draws"), "100")
                self.assertTrue(math.isclose(float(header(text, "MI threshold")), expected_cutoff,
                                             rel_tol=0, abs_tol=5e-7))
            cwl_output, cwl_manifest, _ = self.successful_run(
                root / "cwl", expression, hubs, "--profile", "legacy", engine="cwl", bootstrap_num=6)
            self.assertEqual(cwl_manifest["scientific_options"], options)
            for name in FINAL_FILES[:3]:
                self.assertEqual((wdl_output / name).read_bytes(), (cwl_output / name).read_bytes(), name)
            self.assertEqual(normalized_parameters(wdl_output / "parameter_info_.txt"),
                             normalized_parameters(cwl_output / "parameter_info_.txt"))
            metadata = (wdl_output / "bootstrap_info_.txt").read_text(encoding="utf-8")
            self.assertNotIn("Minimum recurrence:", metadata)
            self.assertIn("Bonferroni corrected (0.05) alpha:", metadata)
            self.assertIn("mu:", metadata)
            self.assertIn("sigma:", metadata)

    def test_raw_graph_opt_in_matches_default_in_memory_consensus(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = root / "inputs"
            fixture.mkdir()
            expression, hubs = write_multihub_dpi_inputs(fixture)
            baseline_options = baseline_files = baseline_parameters = None
            modes = (("default", ()), ("raw", ("--write-raw-graphs",)),
                     ("verified", ("--verify-raw-hashes",)))
            for engine in ("sprocket", "cwl"):
                for mode, flags in modes:
                    with self.subTest(engine=engine, mode=mode):
                        verify = mode == "verified"
                        collect = mode == "default"
                        options = ["--network-type", "TF", "-k", "2", *flags]
                        output, manifest, outputs = self.successful_run(
                            root / (engine + "_" + mode),
                            expression, hubs, *options, engine=engine, bootstrap_num=3)
                        self.assertIs(manifest["verify_raw_hashes"], verify)
                        self.assertIs(manifest["in_memory_consensus"], collect)
                        self.assertNotIn("verify_raw_hashes", manifest["scientific_options"])
                        if engine == "sprocket":
                            receipt_path = Path(outputs["SJARACNe.consensus_provenance"])
                        else:
                            engine_outputs = json.loads(
                                (output / "engine.stdout.log").read_text(encoding="utf-8"))
                            artifact = engine_outputs["consensus_provenance"]
                            location = artifact.get("path") or artifact["location"]
                            parsed = urlparse(location)
                            receipt_path = Path(unquote(parsed.path)
                                                if parsed.scheme == "file" else location)
                        self.assertTrue(receipt_path.is_file(), receipt_path)
                        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                        self.assertEqual(receipt["raw_hash_verification"], {
                            "requested": verify, "performed": verify,
                            "method": "not-applicable" if collect else ("sha256" if verify else "not-reverified")})
                        if collect:
                            self.assertEqual(receipt["adjacencies"], [])
                            self.assertEqual([item["seed"] for item in receipt["collected_resamples"]], [1, 2, 3])
                        else:
                            self.assertEqual([item["seed"] for item in receipt["adjacencies"]], [1, 2, 3])
                            for item in receipt["adjacencies"]:
                                self.assertIs(item["content_verified"], verify)
                        self.assertEqual(receipt["parameters"], manifest["scientific_options"])
                        files = tuple((output / name).read_bytes() for name in FINAL_FILES[:3])
                        parameters = normalized_parameters(output / "parameter_info_.txt")
                        if baseline_options is None:
                            baseline_options = manifest["scientific_options"]
                            baseline_files = files
                            baseline_parameters = parameters
                        else:
                            self.assertEqual(manifest["scientific_options"], baseline_options)
                            for name, actual, expected in zip(FINAL_FILES[:3], files, baseline_files):
                                self.assertEqual(actual, expected, name)
                            self.assertEqual(parameters, baseline_parameters)

    def test_native_consensus_cwl_wdl_parity_and_offset_zero_control(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expression, hubs = write_multihub_dpi_inputs(root)
            for offset in (0, 0.025):
                with self.subTest(offset=offset):
                    options = ("--network-type", "TF", "-k", "2", "--dpi-offset", str(offset))
                    wdl, manifest, outputs = self.successful_run(root / ("wdl_" + str(offset)),
                        expression, hubs, *options, bootstrap_num=3)
                    cwl, other, _ = self.successful_run(root / ("cwl_" + str(offset)),
                        expression, hubs, *options, engine="cwl", bootstrap_num=3)
                    self.assertEqual(manifest["scientific_options"], other["scientific_options"])
                    engine_outputs = json.loads((cwl / "engine.stdout.log").read_text(encoding="utf-8"))
                    engine_root = Path(other["engine_output_dir"]).resolve()
                    self.assertEqual(outputs["SJARACNe.adjacencies"], [])
                    self.assertEqual(engine_outputs["adjacencies"], [])
                    for key in ("run_provenance", "native_stdout", "native_stderr"):
                        self.assertEqual(len(engine_outputs[key]), 3)
                        for artifact in engine_outputs[key]:
                            location = artifact.get("path") or artifact["location"]
                            parsed = urlparse(location)
                            path = Path(unquote(parsed.path) if parsed.scheme == "file" else location).resolve()
                            self.assertTrue(path.is_file(), (key, location))
                            self.assertIn(engine_root, path.parents, (key, location))
                    for folder in (wdl, cwl):
                        with (folder / "consensus_network_3col_.txt").open(encoding="utf-8") as handle:
                            network = {(r["source"], r["target"]): r["MI"] for r in csv.DictReader(handle, delimiter="\t")}
                        with (folder / "consensus_network_ncol_.txt").open(encoding="utf-8") as handle:
                            enhanced = {(r["source"], r["target"]): r["MI"] for r in csv.DictReader(handle, delimiter="\t")}
                        self.assertEqual(network, enhanced)
                    for name in FINAL_FILES[:3]:
                        self.assertEqual((wdl / name).read_bytes(), (cwl / name).read_bytes(), name)
                    # Native headers contain engine-local paths, so compare the
                    # scientific tolerance directly rather than path strings.
                    for folder in (wdl, cwl):
                        text = (folder / "parameter_info_.txt").read_text(encoding="utf-8")
                        self.assertEqual(float(header(text, "DPI epsilon binary64")), offset)
                        self.assertEqual(header(text, "Consensus input runs B"), "3")
                        self.assertEqual(header(text, "Consensus minimum recurrence K"), "2")

    def test_network_qc_publishes_equivalent_reports_by_default_in_both_engines(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expression, hubs = write_multihub_dpi_inputs(root)
            options = ("--network-type", "TF", "-k", "1")
            baseline, baseline_manifest, _ = self.successful_run(
                root / "without QC", expression, hubs, *options, "--no-network-qc", bootstrap_num=2)
            self.assertIs(baseline_manifest["network_qc"], False)
            qc_files = {
                "network_qc_html": "network_qc.html",
                "network_qc_summary": "network_qc_summary.tsv",
                "network_qc_drivers": "network_qc_drivers.tsv",
            }
            for key, filename in qc_files.items():
                self.assertNotIn(key, baseline_manifest["published_outputs"])
                self.assertFalse((baseline / filename).exists())

            symbols = dict(line.split("\t", 2)[:2]
                           for line in expression.read_text(encoding="utf-8").splitlines()[1:])
            wdl_metrics = None
            for engine, order in (("sprocket", "consensus-first"),
                                  ("cwl", "consensus-first"), ("cwl", "dpi-first")):
                with self.subTest(engine=engine, order=order):
                    output, manifest, _ = self.successful_run(
                        root / f"{engine} {order}", expression, hubs, *options,
                        "--consensus-order", order, engine=engine, bootstrap_num=2)
                    self.assertIs(manifest["network_qc"], True)
                    html = (output / qc_files["network_qc_html"]).read_text(encoding="utf-8")
                    self.assertIn('<tbody><tr><th scope="row">Network type</th><td>TF</td>', html)
                    for key, filename in qc_files.items():
                        report = output / filename
                        self.assertTrue(report.is_file(), filename)
                        self.assertEqual(manifest["published_outputs"][key]["sha256"], sha256(report))
                    with (output / qc_files["network_qc_summary"]).open(encoding="utf-8") as handle:
                        summary = {row["metric"]: row["value"]
                                   for row in csv.DictReader(handle, delimiter="\t")}
                    network = output / "consensus_network_3col_.txt"
                    with network.open(encoding="utf-8") as handle:
                        edges = list(csv.DictReader(handle, delimiter="\t"))
                    self.assertEqual(int(summary["edges"]), len(edges))
                    with (output / qc_files["network_qc_drivers"]).open(encoding="utf-8") as handle:
                        drivers = list(csv.DictReader(handle, delimiter="\t"))
                    self.assertEqual(len(drivers), len(hubs.read_bytes().splitlines()))
                    for driver in drivers:
                        identifier = driver["driver"]
                        self.assertEqual(driver["geneSymbol"], symbols[identifier])
                        incoming = sum(edge["target"] == identifier for edge in edges)
                        outgoing = sum(edge["source"] == identifier for edge in edges)
                        self.assertEqual(int(driver["incoming_edges"]), incoming)
                        self.assertEqual(int(driver["target_count"]), outgoing)
                        self.assertEqual(int(driver["total_edges"]), incoming + outgoing)
                    self.assertEqual(int(summary["requested_drivers"]), len(hubs.read_bytes().splitlines()))
                    self.assertEqual(int(summary["nodes"]) + int(summary["isolated_nodes"]),
                                     len(expression.read_bytes().splitlines()) - 1)
                    if order == "consensus-first":
                        self.assertEqual(manifest["scientific_options"], baseline_manifest["scientific_options"])
                        for name in FINAL_FILES[:3]:
                            self.assertEqual((baseline / name).read_bytes(), (output / name).read_bytes())
                        metrics = tuple((output / qc_files[key]).read_bytes()
                                        for key in ("network_qc_summary", "network_qc_drivers"))
                        if wdl_metrics is None:
                            wdl_metrics = metrics
                        else:
                            self.assertEqual(metrics, wdl_metrics)

    def test_missing_network_type_and_legacy_conflicts_fail_before_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expression, hubs = write_multihub_dpi_inputs(root)
            for name, options, diagnostic in (
                    ("missing", (), "network_type"),
                    ("explicit_pb_without_type", ("-pb", "0.001"), "network_type"),
                    ("legacy_dynamic", ("--profile", "legacy", "--dynamic-dpi"), "legacy")):
                with self.subTest(name=name):
                    process, output = self.run_cli(root / name, expression, hubs, *options)
                    self.assertNotEqual(process.returncode, 0)
                    self.assertIn(diagnostic, process.stdout + process.stderr)
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
