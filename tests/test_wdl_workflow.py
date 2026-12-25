"""Ordinary task-plumbing regressions; no WDL runner or installed binary needed."""
import contextlib
import importlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


WDL = importlib.import_module("SJARACNe.bin.wdl_workflow")


def validate_current(parameters, observation_count):
    """Supply the required network role, except where a test targets omission."""
    if isinstance(parameters, dict):
        parameters = {"network_type": "TF", **parameters}
    return WDL.validate_parameters(parameters, observation_count)


@contextlib.contextmanager
def work_directory():
    previous = Path.cwd()
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary).resolve()
        os.chdir(root)
        try:
            yield root
        finally:
            os.chdir(previous)


class TestWdlParameters(unittest.TestCase):
    def test_workflow_defaults_and_null_inputs(self):
        values = validate_current({}, 100)
        for name, expected in {
            "bootstrap_num": 100, "subsample_spec": "80%", "depth": 40,
            "profile": "current", "network_type": "TF",
            "sampling_method": "without-replacement",
            "p_value_bootstrap": 0.001, "apmi_null_model": "pchip",
            "dynamic_dpi": True,
            "min_recurrence": 15, "dpi_offset": 0.05, "p_value_consensus": None,
        }.items():
            self.assertEqual(values[name], expected, name)
        self.assertNotIn('tolerance', values)
        self.assertEqual(values, validate_current(
            {name: None for name in WDL.OPTION_NAMES if name != 'network_type'}, 100))

    def test_current_requires_network_type_and_uses_explicit_tf_sig_defaults(self):
        for parameters in ({}, {'p_value_bootstrap': 0.001}, {'apmi_null_model': 'pchip'}):
            with self.subTest(parameters=parameters), self.assertRaisesRegex(ValueError, 'network_type'):
                WDL.validate_parameters(parameters, 100)
        for network in ('TF', 'SIG'):
            values = WDL.validate_parameters({'network_type': network}, 100)
            self.assertEqual(values['p_value_bootstrap'], 0.001)
            self.assertEqual(values['min_recurrence'], 15)
            self.assertEqual(values['dpi_offset'], 0.05)
            self.assertEqual(values['apmi_null_model'], 'pchip')
            self.assertTrue(values['dynamic_dpi'])
            self.assertEqual(values['subsample_spec'], '80%')
            values = WDL.validate_parameters({'network_type': network, 'p_value_bootstrap': 0.007}, 100)
            self.assertEqual(values['p_value_bootstrap'], 0.007)

    def test_legacy_profile_reconstructs_full_size_replacement_configuration(self):
        values = WDL.validate_parameters({'profile': 'legacy'}, 100)
        for key, expected in {'sampling_method': 'with-replacement', 'subsample_spec': None,
                'apmi_null_model': 'affine', 'p_value_bootstrap': 1e-7, 'dynamic_dpi': False,
                'tolerance': 0, 'p_value_consensus': 1e-5, 'min_recurrence': None,
                'depth': 40, 'bootstrap_num': 100}.items():
            self.assertEqual(values[key], expected, key)
        for forbidden in ({'subsample_spec': '80%'}, {'sampling_method': 'without-replacement'},
                          {'apmi_null_model': 'pchip'}, {'dynamic_dpi': True}, {'min_recurrence': 6}):
            with self.subTest(forbidden=forbidden), self.assertRaises(ValueError):
                WDL.validate_parameters({'profile': 'legacy', **forbidden}, 100)

    def test_pchip_uses_resolved_m_and_native_ceil_operation(self):
        cases = [(100, "80%", 80), (517, "80%", 414),
                 (805, "80%", 644), (101, "73.5%", 75), (100, "80", 80)]
        for population, spec, expected in cases:
            with self.subTest(population=population, spec=spec):
                with mock.patch("SJARACNe.apmi_cutoff.get_mi_cutoff", return_value=0.1) as cutoff:
                    values = validate_current({"apmi_null_model": "pchip",
                        "p_value_bootstrap": 0.001, "subsample_spec": spec}, population)
                cutoff.assert_called_once_with(expected, 0.001)
                self.assertEqual(values["subsample_spec"], spec)

    def test_pchip_bounds_are_checked_by_shared_callable(self):
        for selected in (50, 80, 10000):
            with self.subTest(selected=selected):
                self.assertEqual(validate_current({"apmi_null_model": "pchip",
                    "p_value_bootstrap": 0.001, "subsample_spec": str(selected)}, selected)["depth"], 40)
        invalid = [({"subsample_spec": "49"}, 100),
                   ({"subsample_spec": "10001"}, 10001),
                   ({"depth": 20}, 100), ({"p_value_bootstrap": 1e-8}, 100),
                   ({"p_value_bootstrap": 0.1}, 100)]
        for extra, population in invalid:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                validate_current({"apmi_null_model": "pchip",
                    "p_value_bootstrap": 0.001, **extra}, population)

    def test_probability_one_bypasses_pchip_conversion(self):
        with mock.patch("SJARACNe.apmi_cutoff.get_mi_cutoff",
                        side_effect=AssertionError("p=1 must not request a cutoff")):
            values = validate_current({"apmi_null_model": "pchip",
                "p_value_bootstrap": 1, "depth": 1, "subsample_spec": "2"}, 2)
        self.assertEqual(values["p_value_bootstrap"], 1)
        self.assertEqual(values["depth"], 1)

    def test_consensus_default_and_explicit_legacy_selection(self):
        self.assertEqual(validate_current({"bootstrap_num": 15}, 100)["min_recurrence"], 15)
        with self.assertRaisesRegex(ValueError, "minimum recurrence exceeds bootstrap_num"):
            validate_current({"bootstrap_num": 14}, 100)
        values = validate_current({"bootstrap_num": 2, "min_recurrence": 1}, 100)
        self.assertEqual(values["min_recurrence"], 1)
        values = validate_current({"bootstrap_num": 2, "p_value_consensus": 1e-5, "consensus_order": "dpi-first"}, 100)
        self.assertIsNone(values["min_recurrence"])
        self.assertEqual(values["p_value_consensus"], 1e-5)
        for options in ({"bootstrap_num": 2},
                        {"bootstrap_num": 2, "min_recurrence": 3},
                        {"min_recurrence": 6, "p_value_consensus": 0.01}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                validate_current(options, 100)

    def test_dynamic_conflicts_and_tuning_requires_enabled_dynamic_mode(self):
        for fixed in (0, 0.1, 1):
            with self.subTest(fixed=fixed), self.assertRaisesRegex(ValueError, "conflicts"):
                validate_current({"dynamic_dpi": True, "tolerance": fixed}, 100)
        for key, value in (("dpi_href", 479), ("dpi_slope", 0.05), ("dpi_max", 0.3)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "require dynamic_dpi"):
                validate_current({'dynamic_dpi': False, key: value}, 100)
        values = validate_current({"dynamic_dpi": True}, 100)
        self.assertNotIn("tolerance", values)
        for key in ("dpi_href", "dpi_slope", "dpi_max"):
            self.assertNotIn(key, values, "Native executable must own omitted tuning defaults")
        values = validate_current({"dynamic_dpi": True, "dpi_href": 2,
            "dpi_slope": 0.1, "dpi_max": 0}, 100)
        self.assertEqual(values["dpi_max"], 0)

    def test_invalid_parameter_types_ranges_and_nonfinite_values(self):
        cases = {
            "bootstrap_num": (True, 0, -1, 1.0, "100", 2147483648),
            "depth": (True, 0, -1, 40.0, "40"),
            "min_recurrence": (True, 0, -1, 1.0, 101),
            "p_value_bootstrap": (True, 0, -1, 1.1, "0.001", float("nan"), float("inf")),
            "p_value_consensus": (True, 0, -1, 1.1, float("nan"), float("inf")),
            "tolerance": (True, -0.1, 1.1, "0", float("nan"), float("inf")),
            "dynamic_dpi": (0, 1, "true"),
            "apmi_null_model": (True, "gpd", "legacy", "PCHIP"),
            "network_type": (True, 'unknown', 1),
            "profile": (True, 'unknown', 1),
            "sampling_method": (True, 'unknown', 1),
        }
        for name, invalid_values in cases.items():
            for value in invalid_values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    validate_current({name: value}, 100)
        for name, invalid_values in {
            "dpi_href": (True, 0, -1, 2.0, 2147483648),
            "dpi_slope": (True, 0, -1, float("nan"), float("inf")),
            "dpi_max": (True, -1, 1, float("nan"), float("inf")),
        }.items():
            for value in invalid_values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    validate_current({"dynamic_dpi": True, name: value}, 100)
        for parameters in ([], None, {"unknown": 1}):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                validate_current(parameters, 100)

    def test_subsampling_count_percentage_and_invalid_forms(self):
        for spec in ("2", "100", "100%", "80.0%", ".8%", "00100"):
            population = 1000 if spec == ".8%" else 100
            self.assertEqual(validate_current({'apmi_null_model': 'affine', "subsample_spec": spec}, population)["subsample_spec"], spec)
        for spec in (True, 80, "", "0", "1", "101", "0%", "100.1%", "nan%",
                     "inf%", "80 %", " 80%", "-80", "1e2", "1e2%", "80.0"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                validate_current({'apmi_null_model': 'affine', "subsample_spec": spec}, 100)


class TestWdlNativeCommand(unittest.TestCase):
    @staticmethod
    def command(options=None, request=None):
        values = validate_current(options or {}, 100)
        request = {"exp_file": "/expression with space;$(literal).exp",
                   "probe_file": "/hubs 'quoted';literal.txt", "seed": 1, **(request or {})}
        return WDL.native_command(request, values)

    def test_sampling_and_scientific_options_map_to_native_flags(self):
        command = self.command()
        self.assertEqual(command[command.index("-s") + 1], command[command.index("-l") + 1])
        for flag, expected in (("-u", "80%"), ("-N", "40"), ("-p", "0.001"),
                               ("-a", "adaptive_partitioning"), ("-S", "1"),
                               ("-o", "TF_run_001.adj")):
            self.assertEqual(command[command.index(flag) + 1], expected)
        self.assertNotIn("-r", command)
        self.assertEqual(command[command.index('-M') + 1], 'pchip')
        self.assertIn('--raw-mi', command)
        self.assertNotIn('--dynamic-dpi', command)
        self.assertNotIn('-e', command)
        self.assertEqual(Path(command[0]), WDL.PACKAGE / "bin/sjaracne.exe")

    def test_legacy_profile_maps_to_native_replacement_affine_and_strict_dpi(self):
        command = self.command({'profile': 'legacy', 'network_type': None})
        self.assertEqual(command[command.index('-r') + 1], '1')
        self.assertNotIn('-u', command)
        self.assertNotIn('-M', command)
        self.assertNotIn('--dynamic-dpi', command)
        self.assertEqual(float(command[command.index('-p') + 1]), 1e-7)
        self.assertEqual(float(command[command.index('-e') + 1]), 0)

    def test_paths_with_shell_characters_are_literal_argv_elements(self):
        request = {"exp_file": "/input 'quoted';$(do_not_run).exp",
                   "probe_file": '/hubs `literal` "quoted".txt',
                   "aracne_config_dir": "/config ; $(literal)"}
        command = self.command(request=request)
        for flag, key in (("-i", "exp_file"), ("-s", "probe_file"),
                          ("-l", "probe_file"), ("-H", "aracne_config_dir")):
            self.assertEqual(command[command.index(flag) + 1], request[key])
        self.assertIsInstance(command, list)

    def test_fixed_zero_fixed_one_and_dynamic_flags(self):
        for tolerance in (0, 1):
            command = self.command({"tolerance": tolerance, "consensus_order": "dpi-first"})
            self.assertEqual(float(command[command.index("-e") + 1]), tolerance)
            self.assertNotIn("--dynamic-dpi", command)
        command = self.command({"dynamic_dpi": True, "consensus_order": "dpi-first"})
        self.assertIn("--dynamic-dpi", command)
        for flag in ("-e", "--dpi-href", "--dpi-slope", "--dpi-max"):
            self.assertNotIn(flag, command)
        command = self.command({"dynamic_dpi": True, "consensus_order": "dpi-first", "dpi_href": 2,
            "dpi_slope": 0.1, "dpi_max": 0, "apmi_null_model": "pchip",
            "p_value_bootstrap": 0.001, "subsample_spec": "80"})
        for flag, expected in (("--dpi-href", "2"), ("--dpi-slope", "0.1"),
                               ("--dpi-max", "0"), ("-M", "pchip"), ("-u", "80")):
            self.assertEqual(command[command.index(flag) + 1], expected)
        self.assertNotIn("-e", command)

    def test_seed_names_do_not_repeat_above_999(self):
        expected = {1: "TF_run_001.adj", 9: "TF_run_009.adj", 999: "TF_run_999.adj",
                    1000: "TF_run_1000.adj", 1001: "TF_run_1001.adj"}
        self.assertEqual({seed: WDL.adjacency_name(seed) for seed in expected}, expected)
        for seed in (True, 0, -1, 1.0, "1", 2147483648):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                WDL.adjacency_name(seed)
        for seed in (0, True, 101):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                self.command(request={"seed": seed})


class TestWdlFiles(unittest.TestCase):
    def test_workflow_shell_blocks_use_lf_after_windows_checkout(self):
        workflow = WDL.PACKAGE / "wdl/sjaracne.wdl"
        self.assertNotIn(b"\r", workflow.read_bytes())
        attributes = (WDL.PACKAGE.parent / ".gitattributes").read_text(encoding="utf-8")
        self.assertIn("*.wdl text eol=lf", attributes)

    def test_lf_normalization_preserves_bytes_order_and_source(self):
        block = 1024 * 1024
        cases = [b"already\nLF\n", b"a\r\nb\rc\nlast\r", b"", b"\r\n\r\n",
                 b"x" * (block - 1) + b"\r\ny\rfinal",
                 b"x" * (block - 1) + b"\ry\r\nfinal\r",
                 b"\xef\xbb\xbfheader\r\n\xc3\xa9\t1\r"]
        with work_directory() as root:
            for number, content in enumerate(cases):
                with self.subTest(number=number):
                    source, destination = root / (str(number) + ".in"), root / (str(number) + ".out")
                    source.write_bytes(content)
                    WDL.normalize_lf(source, destination)
                    self.assertEqual(source.read_bytes(), content)
                    self.assertEqual(destination.read_bytes(), content.replace(b"\r\n", b"\n").replace(b"\r", b"\n"))

    def test_normalization_never_overwrites_destination_or_source(self):
        with work_directory() as root:
            source, destination = root / "input", root / "output"
            source.write_bytes(b"A\r\nB\r")
            destination.write_bytes(b"keep")
            for target in (source, destination):
                with self.subTest(target=target), self.assertRaises(FileExistsError):
                    WDL.normalize_lf(source, target)
            self.assertEqual(source.read_bytes(), b"A\r\nB\r")
            self.assertEqual(destination.read_bytes(), b"keep")

    def test_json_requires_object_and_rejects_nonfinite_constants(self):
        with work_directory() as root:
            path = root / "request.json"
            for text in ('[]', 'null', '1', '{"value": NaN}',
                         '{"value": Infinity}', '{"value": -Infinity}'):
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        WDL.read_json(path)
            path.write_text('{"path": "spaces ; $(literal)", "n": 1}', encoding="utf-8")
            self.assertEqual(WDL.read_json(path), {"path": "spaces ; $(literal)", "n": 1})


class TestWdlTaskBoundaries(unittest.TestCase):
    @staticmethod
    def inputs(root, observations=100):
        folder = root / "input files"
        folder.mkdir()
        expression, hubs = folder / "expression.exp", folder / "hubs.txt"
        expression.write_bytes(("isoformId\tgeneSymbol\t" + "\t".join("s%d" % i for i in range(observations))
            + "\r\nA\tSYMBOL_A\t" + "\t".join(str(i) for i in range(observations))
            + "\r\nB\tSYMBOL_B\t" + "\t".join(str(observations-i) for i in range(observations))
            + "\r\n").encode("ascii"))
        hubs.write_bytes(b"A\r\nB\r\nA\r\nMISSING\r\n")
        return expression, hubs

    def prepare(self, root, options=None, mi_backend="cpu", *, execution=None):
        expression, hubs = self.inputs(root)
        request = {"exp_file": str(expression), "probe_file": str(hubs),
                   "parameters": {"network_type": "TF", **(options or {})}, "mi_backend": mi_backend,
                   **(execution or {})}
        fingerprint = {"native_sha256": "frozen-binary", "python_runtime": {"module.py": "frozen"}}
        if mi_backend == "cuda":
            fingerprint["native_cuda_sha256"] = "frozen-cuda-binary"
        with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint):
            WDL.prepare(request)
        return request, fingerprint

    def test_prepare_validates_overlap_normalizes_and_preserves_originals(self):
        with work_directory() as root:
            request, fingerprint = self.prepare(root)
            settings = WDL.read_json(root / "parameters.json")
            self.assertEqual(settings["schema"], WDL.SCHEMA)
            self.assertEqual(settings["observation_count"], 100)
            self.assertEqual(settings["runtime"], fingerprint)
            for key, normalized in (("exp_file", "expression.exp"), ("probe_file", "hubs.txt")):
                original = Path(request[key]).read_bytes()
                self.assertIn(b"\r\n", original)
                self.assertEqual(Path(normalized).read_bytes(), original.replace(b"\r\n", b"\n"))
                self.assertEqual(settings["input_sha256"][key], WDL.sha256(normalized))
                self.assertEqual(settings["original_input_sha256"][key], WDL.sha256(request[key]))
            validation = Path("hub_overlap_validation.txt").read_text(encoding="utf-8")
            self.assertIn("status\tpassed\n", validation)
            self.assertIn("hub_genes_matched\t2\n", validation)
            self.assertIn("hub_genes_missing\t1\n", validation)
            self.assertIn("hub_duplicates_ignored\t1\n", validation)

    def test_invalid_options_fail_before_runtime_or_outputs(self):
        with work_directory() as root:
            expression, hubs = self.inputs(root)
            with mock.patch.object(WDL, "runtime_fingerprint") as runtime:
                with self.assertRaises(ValueError):
                    WDL.prepare({"exp_file": str(expression), "probe_file": str(hubs),
                                 "parameters": {"network_type": "TF", "bootstrap_num": 2}})
                runtime.assert_not_called()
            for name in ("parameters.json", "expression.exp", "hubs.txt", "hub_overlap_validation.txt"):
                self.assertFalse(Path(name).exists(), name)

    def test_zero_overlap_fails_before_normalized_inputs_are_published(self):
        with work_directory() as root:
            expression, hubs = self.inputs(root)
            hubs.write_bytes(b"not_present\n")
            with mock.patch.object(WDL, "runtime_fingerprint", return_value={}):
                with self.assertRaises(SystemExit):
                    WDL.prepare({"exp_file": str(expression), "probe_file": str(hubs),
                                 "parameters": {"network_type": "TF"}})
            for name in ("expression.exp", "hubs.txt", "parameters.json"):
                self.assertFalse(Path(name).exists(), name)

    def test_checked_settings_rejects_schema_runtime_and_input_drift(self):
        with work_directory() as root:
            _, fingerprint = self.prepare(root)
            request = {"settings": str(root / "parameters.json"),
                       "exp_file": str(root / "expression.exp"), "probe_file": str(root / "hubs.txt")}
            with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint):
                self.assertEqual(WDL.checked_settings(request)["schema"], WDL.SCHEMA)
                Path(request["probe_file"]).write_bytes(b"changed\n")
                with self.assertRaisesRegex(ValueError, "Prepared input changed"):
                    WDL.checked_settings(request)
            with mock.patch.object(WDL, "runtime_fingerprint", return_value={"changed": True}):
                with self.assertRaisesRegex(ValueError, "runtime/configuration differs"):
                    WDL.checked_settings(request)
            settings = WDL.read_json(request["settings"])
            settings["schema"] = "foreign"
            Path(request["settings"]).write_text(json.dumps(settings), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema"):
                WDL.checked_settings(request)

    def test_infer_records_exact_seed_argv_and_successful_output_hash(self):
        with work_directory() as root:
            _, fingerprint = self.prepare(root)
            request = {"settings": str(root / "parameters.json"), "seed": 1,
                       "exp_file": str(root / "expression.exp"), "probe_file": str(root / "hubs.txt")}

            def native(command, stdout, stderr, check):
                self.assertFalse(check)
                self.assertIsInstance(command, list)
                Path(command[command.index("-o") + 1]).write_bytes(b"> parameters\nA\tB\t0.5\n")
                stdout.write("native success")
                return SimpleNamespace(returncode=0)

            with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint):
                with mock.patch.object(WDL.subprocess, "run", side_effect=native) as launch:
                    WDL.infer(request)
                    launch.assert_called_once()
                provenance = WDL.read_json("run_provenance.json")
                self.assertEqual(provenance["seed"], 1)
                self.assertEqual(provenance["returncode"], 0)
                self.assertEqual(provenance["runtime"], fingerprint)
                self.assertEqual(provenance["adjacency_sha256"], WDL.sha256("TF_run_001.adj"))
                self.assertEqual(provenance["adjacency_size_bytes"], Path("TF_run_001.adj").stat().st_size)
                self.assertEqual(provenance["prepared_settings_sha256"], WDL.sha256(request["settings"]))
                self.assertEqual(provenance["argv"], launch.call_args.args[0])
                with mock.patch.object(WDL.subprocess, "run") as repeat:
                    with self.assertRaisesRegex(ValueError, "overwrite"):
                        WDL.infer(request)
                    repeat.assert_not_called()

    def test_infer_failure_records_provenance_and_raises(self):
        with work_directory() as root:
            _, fingerprint = self.prepare(root)
            request = {"settings": str(root / "parameters.json"), "seed": 1,
                       "exp_file": str(root / "expression.exp"), "probe_file": str(root / "hubs.txt")}
            with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint), \
                    mock.patch.object(WDL.subprocess, "run", return_value=SimpleNamespace(returncode=7)), \
                    mock.patch.object(WDL.sys, "stderr"):
                with self.assertRaisesRegex(RuntimeError, "Native inference failed"):
                    WDL.infer(request)
            provenance = WDL.read_json("run_provenance.json")
            self.assertEqual(provenance["returncode"], 7)
            self.assertNotIn("adjacency_sha256", provenance)
            self.assertFalse(Path("TF_run_001.adj").exists())

    def test_cuda_infer_uses_the_prepared_backend_and_records_the_actual_device(self):
        with work_directory() as root:
            _, fingerprint = self.prepare(root, mi_backend="cuda")
            request = {"settings": str(root / "parameters.json"), "seed": 1,
                       "exp_file": str(root / "expression.exp"), "probe_file": str(root / "hubs.txt")}
            executable = WDL.PACKAGE / "bin/sjaracne-cuda.exe"

            def native(command, stdout, stderr, check):
                self.assertEqual(command[0], str(executable))
                self.assertEqual(command[command.index("--mi-backend") + 1], "cuda")
                self.assertIn("--raw-mi", command)
                stdout.write(WDL.CUDA_DEVICE_PREFIX + "NVIDIA test GPU\n")
                Path(command[command.index("-o") + 1]).write_bytes(b"> parameters\nA\tB\t0.5\n")
                return SimpleNamespace(returncode=0)

            with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint), \
                    mock.patch.object(WDL, "cuda_executable", return_value=executable), \
                    mock.patch.object(WDL.subprocess, "run", side_effect=native) as launch:
                WDL.infer(request)
                launch.assert_called_once()
            provenance = WDL.read_json("run_provenance.json")
            self.assertEqual(provenance["mi_backend"], "cuda")
            self.assertEqual(provenance["cuda_device"], "NVIDIA test GPU")
            self.assertEqual(provenance["cuda_configuration"], WDL.CUDA_CONFIGURATION)
            self.assertEqual(provenance["runtime"], fingerprint)
            self.assertEqual(provenance["adjacency_sha256"], WDL.sha256("TF_run_001.adj"))

    def test_cuda_infer_rejects_a_success_without_device_provenance(self):
        with work_directory() as root:
            _, fingerprint = self.prepare(root, mi_backend="cuda")
            request = {"settings": str(root / "parameters.json"), "seed": 1,
                       "exp_file": str(root / "expression.exp"), "probe_file": str(root / "hubs.txt")}
            executable = WDL.PACKAGE / "bin/sjaracne-cuda.exe"
            with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint), \
                    mock.patch.object(WDL, "cuda_executable", return_value=executable), \
                    mock.patch.object(WDL.subprocess, "run", return_value=SimpleNamespace(returncode=0)):
                with self.assertRaisesRegex(RuntimeError, "did not report its device"):
                    WDL.infer(request)
            self.assertNotIn("adjacency_sha256", WDL.read_json("run_provenance.json"))

    def test_cuda_batch_submits_one_command_and_publishes_ordered_seed_receipts(self):
        for first_seed, count in ((998, 3), (1000, 1)):
            with self.subTest(count=count), work_directory() as root:
                _, fingerprint = self.prepare(root, {"bootstrap_num": 1000}, mi_backend="cuda")
                request = {"settings": str(root / "parameters.json"), "first_seed": first_seed,
                           "seed_count": count, "exp_file": str(root / "expression.exp"),
                           "probe_file": str(root / "hubs.txt")}
                executable = WDL.PACKAGE / "bin/sjaracne-cuda.exe"
                seeds = list(range(first_seed, first_seed + count))

                def native(command, stdout, stderr, check):
                    self.assertEqual(command[command.index("-S") + 1], str(first_seed))
                    self.assertEqual(command[command.index("-o") + 1], WDL.adjacency_name(first_seed))
                    if count > 1:
                        self.assertEqual(command[-2:], ["--cuda-seed-count", str(count)])
                    else:
                        self.assertNotIn("--cuda-seed-count", command)
                    for seed in seeds:
                        if count > 1:
                            stdout.write(f"[BATCH] seed={seed}\n")
                        stdout.write(WDL.CUDA_DEVICE_PREFIX + "NVIDIA test GPU\n")
                        stdout.write(f"seed log {seed}\n")
                        Path(WDL.adjacency_name(seed)).write_text(str(seed), encoding="ascii")
                    stderr.write("batch diagnostic\n")
                    return SimpleNamespace(returncode=0)

                with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint), \
                        mock.patch.object(WDL, "cuda_executable", return_value=executable), \
                        mock.patch.object(WDL.subprocess, "run", side_effect=native) as launch:
                    WDL.infer_batch(request)
                    launch.assert_called_once()
                outputs = Path("adjacencies.txt").read_text(encoding="utf-8").splitlines()
                receipts = Path("run_provenance.txt").read_text(encoding="utf-8").splitlines()
                stdout_paths = Path("native_stdout.txt").read_text(encoding="utf-8").splitlines()
                stderr_paths = Path("native_stderr.txt").read_text(encoding="utf-8").splitlines()
                self.assertEqual(outputs, [WDL.adjacency_name(seed) for seed in seeds])
                self.assertEqual(len(receipts), count)
                for seed, output, receipt, stdout_path, stderr_path in zip(
                        seeds, outputs, receipts, stdout_paths, stderr_paths, strict=True):
                    record = WDL.read_json(receipt)
                    self.assertEqual(record["seed"], seed)
                    self.assertEqual(record["argv"], launch.call_args.args[0])
                    self.assertEqual(record["adjacency_sha256"], WDL.sha256(output))
                    self.assertEqual(record["cuda_batch"], {"first_seed": first_seed, "seed_count": count})
                    self.assertEqual(record["cuda_device"], "NVIDIA test GPU")
                    self.assertIn(f"seed log {seed}\n", Path(stdout_path).read_text(encoding="utf-8"))
                    self.assertEqual(Path(stderr_path).read_text(encoding="utf-8"), "batch diagnostic\n")

    def test_failed_cuda_batch_never_publishes_success_receipts(self):
        with work_directory() as root:
            _, fingerprint = self.prepare(root, mi_backend="cuda")
            request = {"settings": str(root / "parameters.json"), "first_seed": 1,
                       "seed_count": 2, "exp_file": str(root / "expression.exp"),
                       "probe_file": str(root / "hubs.txt")}

            def native(command, stdout, stderr, check):
                stdout.write("[BATCH] seed=1\n" + WDL.CUDA_DEVICE_PREFIX + "NVIDIA test GPU\n")
                Path(WDL.adjacency_name(1)).write_bytes(b"partial batch output")
                stderr.write("seed 2 failed\n")
                return SimpleNamespace(returncode=7)

            with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint), \
                    mock.patch.object(WDL, "cuda_executable", return_value=WDL.PACKAGE / "bin/sjaracne-cuda.exe"), \
                    mock.patch.object(WDL.subprocess, "run", side_effect=native), \
                    mock.patch.object(WDL.sys, "stderr"):
                with self.assertRaisesRegex(RuntimeError, "Native CUDA batch failed"):
                    WDL.infer_batch(request)
            self.assertEqual(Path("native.batch.stderr.txt").read_text(encoding="utf-8"), "seed 2 failed\n")
            self.assertEqual(list(root.glob("run_*_provenance.json")), [])
            self.assertFalse(Path("adjacencies.txt").exists())

    def collector_fixture(self, root, mi_backend="cuda"):
        options = {"bootstrap_num": 3, "min_recurrence": 2, "dynamic_dpi": True, "dpi_href": 73}
        execution = ({"cuda_in_memory_consensus": True, "cuda_seeds_per_task": 2}
                     if mi_backend == "cuda" else {"in_memory_consensus": True, "consensus_workers": 2})
        _, fingerprint = self.prepare(root, options, mi_backend=mi_backend, execution=execution)
        return {"settings": str(root / "parameters.json"), "exp_file": str(root / "expression.exp"),
                "probe_file": str(root / "hubs.txt"), "adjacencies": [], "run_provenance": [],
                **execution}, fingerprint

    def test_in_memory_cuda_consensus_keeps_ordered_receipts_and_final_outputs(self):
        with work_directory() as root:
            request, fingerprint = self.collector_fixture(root)

            def native(command, stdout, stderr, check):
                for flag, value in (("-o", "consensus.adj"), ("-S", "1"), ("--consensus-seed-count", "3"),
                                    ("--consensus-batch-size", "2"), ("--consensus-workers", "1"), ("--min-recurrence", "2"),
                                    ("--dpi-href", "73")):
                    self.assertEqual(command[command.index(flag) + 1], value)
                self.assertNotIn("--raw-mi", command)
                self.assertIn("--dynamic-dpi", command)
                for seed, count in enumerate((1, 0, 2), 1):
                    stdout.write(f"[BATCH] seed={seed}\n")
                    stdout.write(WDL.CUDA_DEVICE_PREFIX + "NVIDIA test GPU\n")
                    stdout.write(f"[COLLECTOR] seed={seed} edges={count}\n")
                    if seed in (2, 3):
                        stdout.write(f"[COLLECTOR] checkpoint={seed}\n")
                Path("consensus.adj").write_text(
                    ">  Consensus input runs B 3\n>  Consensus minimum recurrence K 2\n"
                    ">  Consensus final edges 1\n>  Consensus source rows H 2\nA\tB\t0.12345678901234567\nB\n",
                    encoding="utf-8")
                return SimpleNamespace(returncode=0)

            with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint), \
                    mock.patch.object(WDL, "cuda_executable", return_value=WDL.PACKAGE / "bin/sjaracne-cuda.exe"), \
                    mock.patch.object(WDL.subprocess, "run", side_effect=native) as launch:
                WDL.consensus(request)
            launch.assert_called_once()
            self.assertEqual(list(root.glob("TF_run_*.adj")), [])
            self.assertFalse(Path("adjacencies.txt").exists())
            paths = Path("run_provenance.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(paths, [f"run_{i:03d}_provenance.json" for i in (1, 2, 3)])
            records = [WDL.read_json(path) for path in paths]
            self.assertEqual([x["collected_edges"] for x in records], [1, 0, 2])
            self.assertEqual([x["cuda_batch"] for x in records], [
                {"first_seed": 1, "seed_count": 2}, {"first_seed": 1, "seed_count": 2},
                {"first_seed": 3, "seed_count": 1}])
            for seed, record in enumerate(records, 1):
                self.assertEqual(record["seed"], seed)
                self.assertTrue(record["cuda_in_memory_consensus"])
                self.assertNotIn("adjacency_sha256", record)
            evidence = WDL.read_json("consensus_provenance.json")
            self.assertTrue(evidence["cuda_in_memory_consensus"])
            self.assertEqual(evidence["collector_checkpoints"], [2, 3])
            self.assertEqual([x["seed"] for x in evidence["collected_resamples"]], [1, 2, 3])
            self.assertEqual(evidence["raw_hash_verification"],
                             {"requested": False, "performed": False, "method": "not-applicable"})
            self.assertEqual(Path("results/consensus_network_3col_.txt").read_text(encoding="utf-8"),
                             "source\ttarget\tMI\nA\tB\t0.12345678901234567\n")
            self.assertIn("0.12345678901234567", Path("results/consensus_network_ncol_.txt").read_text(encoding="utf-8"))
            self.assertEqual(len(evidence["output_sha256"]), 4)
            for filename, digest in evidence["output_sha256"].items():
                self.assertEqual(WDL.sha256(Path("results") / filename), digest)

    def test_cpu_collector_uses_multiple_workers_and_publishes_seed_receipts(self):
        with work_directory() as root:
            request, fingerprint = self.collector_fixture(root, mi_backend="cpu")

            def native(command, stdout, stderr, check):
                self.assertEqual(command[0], str(WDL.PACKAGE / "bin/sjaracne.exe"))
                self.assertNotIn("--mi-backend", command)
                self.assertEqual(command[command.index("--consensus-workers") + 1], "2")
                self.assertEqual(command[command.index("--consensus-batch-size") + 1], "2")
                for seed in (1, 2, 3):
                    stdout.write(f"[BATCH] seed={seed}\n[COLLECTOR] seed={seed} edges=1\n")
                    if seed in (2, 3):
                        stdout.write(f"[COLLECTOR] checkpoint={seed}\n")
                Path("consensus.adj").write_text(
                    ">  Consensus input runs B 3\n>  Consensus minimum recurrence K 2\n"
                    ">  Consensus final edges 1\n>  Consensus source rows H 2\nA\tB\t0.5\nB\n",
                    encoding="utf-8")
                return SimpleNamespace(returncode=0)

            with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint), \
                    mock.patch.object(WDL.subprocess, "run", side_effect=native) as launch:
                with self.assertRaisesRegex(ValueError, "execution settings differ"):
                    WDL.consensus({**request, "consensus_workers": 1})
                launch.assert_not_called()
                WDL.consensus(request)
                launch.assert_called_once()
            self.assertEqual(list(root.glob("TF_run_*.adj")), [])
            evidence = WDL.read_json("consensus_provenance.json")
            self.assertTrue(evidence["in_memory_consensus"])
            self.assertEqual(evidence["consensus_workers"], 2)
            self.assertEqual(evidence["adjacencies"], [])
            self.assertEqual(evidence["collector_checkpoints"], [2, 3])
            for seed in (1, 2, 3):
                receipt = WDL.read_json(f"run_{seed:03d}_provenance.json")
                self.assertEqual(receipt["seed"], seed)
                self.assertEqual(receipt["mi_backend"], "cpu")
                self.assertNotIn("cuda_device", receipt)
                self.assertNotIn("adjacency_sha256", receipt)

    def test_in_memory_cuda_consensus_rejects_incomplete_or_reordered_folds(self):
        healthy = ("[BATCH] seed=1\n[COLLECTOR] seed=1 edges=1\n"
                   "[BATCH] seed=2\n[COLLECTOR] seed=2 edges=0\n[COLLECTOR] checkpoint=2\n"
                   "[BATCH] seed=3\n[COLLECTOR] seed=3 edges=2\n[COLLECTOR] checkpoint=3\n")
        for log, error in ((healthy.replace("[BATCH] seed=1", "[BATCH] seed=2"), "unexpected seed markers"),
                           (healthy.replace("[COLLECTOR] seed=2 edges=0\n", ""), "fold for seed 2"),
                           (healthy.replace("[COLLECTOR] checkpoint=3\n", ""), "checkpoint events for seed 3")):
            with self.subTest(error=error), work_directory() as root:
                request, fingerprint = self.collector_fixture(root)

                def native(command, stdout, stderr, check):
                    stdout.write(log)
                    return SimpleNamespace(returncode=0)

                with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint), \
                        mock.patch.object(WDL, "cuda_executable", return_value=WDL.PACKAGE / "bin/sjaracne-cuda.exe"), \
                        mock.patch.object(WDL.subprocess, "run", side_effect=native):
                    with self.assertRaisesRegex(RuntimeError, error):
                        WDL.consensus(request)
                self.assertTrue(Path("consensus.native.stdout.txt").is_file())
                self.assertFalse(Path("run_provenance.txt").exists())
                self.assertFalse(Path("consensus_provenance.json").exists())
                self.assertFalse(Path("results").exists())

    def test_in_memory_cuda_consensus_rejects_raw_files_hashes_and_batch_drift(self):
        with work_directory() as root:
            request, fingerprint = self.collector_fixture(root)
            with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint), \
                    mock.patch.object(WDL.subprocess, "run") as launch:
                for overrides in ({"adjacencies": ["unexpected.adj"]}, {"verify_raw_hashes": True},
                                  {"cuda_seeds_per_task": 3}, {"cuda_in_memory_consensus": False}):
                    with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                        WDL.consensus({**request, **overrides})
                launch.assert_not_called()

    def consensus_fixture(self, root, legacy=False):
        options = {"bootstrap_num": 2, "consensus_order": "dpi-first", **({"p_value_consensus": 0.01} if legacy else {"min_recurrence": 1})}
        _, fingerprint = self.prepare(root, options)
        settings = WDL.read_json("parameters.json")
        source = root / "source_networks"
        source.mkdir()
        (source / "native.log").write_text("must never enter consensus inputs", encoding="utf-8")
        adjacencies, records = [], []
        for seed in (1, 2):
            adjacency = source / WDL.adjacency_name(seed)
            adjacency.write_bytes(b"" if seed == 1 else b"> parameters\n")
            record = source / ("seed_%d.json" % seed)
            WDL.write_json(record, {"seed": seed, "returncode": 0, "runtime": fingerprint,
                "input_sha256": settings["input_sha256"], "adjacency_sha256": WDL.sha256(adjacency),
                "prepared_settings_sha256": WDL.sha256(root / "parameters.json")})
            adjacencies.append(str(adjacency))
            records.append(str(record))
        return {"settings": str(root / "parameters.json"), "exp_file": str(root / "expression.exp"),
                "probe_file": str(root / "hubs.txt"), "adjacencies": adjacencies,
                "run_provenance": records}, fingerprint

    def test_consensus_accepts_empty_networks_and_stages_only_exact_adjacencies(self):
        with work_directory() as root:
            request, fingerprint = self.consensus_fixture(root)
            with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint):
                WDL.consensus(request)
            self.assertEqual(sorted(path.name for path in Path("adjacencies").iterdir()),
                             ["TF_run_001.adj", "TF_run_002.adj"])
            self.assertEqual(Path("results/consensus_network_3col_.txt").read_text(), "source\ttarget\tMI\n")
            self.assertIn("Bootstrap networks: 2\n", Path("results/bootstrap_info_.txt").read_text())
            self.assertTrue(Path("results/consensus_network_ncol_.txt").is_file())

    def test_raw_hash_verification_is_optional_and_not_a_scientific_parameter(self):
        for verify in (None, False, True):
            with self.subTest(verify=verify), work_directory() as root:
                request, fingerprint = self.consensus_fixture(root)
                if verify is not None:
                    request["verify_raw_hashes"] = verify
                parameters = WDL.read_json(request["settings"])["parameters"]
                expected = [WDL.read_json(path)["adjacency_sha256"] for path in request["run_provenance"]]
                raw_paths = {Path(path).resolve() for path in request["adjacencies"]}
                actual_sha = WDL.sha256
                raw_hash_calls = []

                def track_hash(path):
                    if Path(path).resolve() in raw_paths:
                        raw_hash_calls.append(Path(path).resolve())
                        if verify is not True:
                            raise AssertionError("Default consensus must not rehash raw adjacency contents")
                    return actual_sha(path)

                with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint), \
                        mock.patch.object(WDL, "sha256", side_effect=track_hash):
                    WDL.consensus(request)
                value = WDL.read_json("consensus_provenance.json")
                self.assertEqual(value["parameters"], parameters)
                self.assertNotIn("verify_raw_hashes", value["parameters"])
                self.assertEqual(value["raw_hash_verification"], {
                    "requested": verify is True, "performed": verify is True,
                    "method": "sha256" if verify is True else "not-reverified"})
                self.assertEqual([item["sha256"] for item in value["adjacencies"]], expected)
                self.assertEqual([item["content_verified"] for item in value["adjacencies"]],
                                 [verify is True] * 2)
                self.assertEqual(len(raw_hash_calls), 2 if verify is True else 0)

    def test_raw_hash_verification_requires_an_actual_boolean(self):
        for value in (None, 0, 1, "true", "false", [], {}):
            with self.subTest(value=value), work_directory() as root:
                request, fingerprint = self.consensus_fixture(root)
                request["verify_raw_hashes"] = value
                with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint):
                    with self.assertRaisesRegex(ValueError, "verify_raw_hashes"):
                        WDL.consensus(request)
                self.assertFalse(Path("adjacencies").exists())
                self.assertFalse(Path("results").exists())

    def test_default_mode_rejects_missing_or_malformed_producer_digests(self):
        for digest in (None, 123, "", "0" * 63, "A" * 64, "g" * 64):
            with self.subTest(digest=digest), work_directory() as root:
                request, fingerprint = self.consensus_fixture(root)
                record_path = Path(request["run_provenance"][0])
                record = WDL.read_json(record_path)
                if digest is None:
                    del record["adjacency_sha256"]
                else:
                    record["adjacency_sha256"] = digest
                record_path.write_text(json.dumps(record), encoding="utf-8")
                with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint):
                    with self.assertRaises(ValueError):
                        WDL.consensus(request)
                self.assertFalse(Path("adjacencies").exists())
                self.assertFalse(Path("results").exists())

    def test_default_mode_validates_optional_producer_sizes(self):
        # Existing receipts omit size; the ordinary fixture tests preserve that
        # compatibility. Once present, it must be an exact nonnegative integer
        # matching the current file, even when content hashing is disabled.
        for size in (None, True, False, -1, "13", 13.0, 0):
            with self.subTest(size=size), work_directory() as root:
                request, fingerprint = self.consensus_fixture(root)
                record_path = Path(request["run_provenance"][1])
                record = WDL.read_json(record_path)
                self.assertGreater(Path(request["adjacencies"][1]).stat().st_size, 0)
                record["adjacency_size_bytes"] = size
                record_path.write_text(json.dumps(record), encoding="utf-8")
                with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint):
                    with self.assertRaises(ValueError):
                        WDL.consensus(request)
                self.assertFalse(Path("adjacencies").exists())
                self.assertFalse(Path("results").exists())

    def test_default_mode_requires_each_raw_adjacency_to_be_a_file(self):
        for directory in (False, True):
            with self.subTest(directory=directory), work_directory() as root:
                request, fingerprint = self.consensus_fixture(root)
                path = Path(request["adjacencies"][0])
                path.unlink()
                if directory:
                    path.mkdir()
                with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint):
                    with self.assertRaises(ValueError):
                        WDL.consensus(request)
                self.assertFalse(Path("adjacencies").exists())
                self.assertFalse(Path("results").exists())

    def test_consensus_rejects_missing_extra_reordered_or_mismatched_evidence_before_staging(self):
        cases = ("missing_adjacency", "extra_adjacency", "missing_record", "reorder_adjacencies",
                 "reorder_records", "wrong_seed", "failed_seed", "runtime", "input_hash", "adjacency_hash", "settings_hash")
        for case in cases:
            with self.subTest(case=case), work_directory() as root:
                request, fingerprint = self.consensus_fixture(root)
                if case == "missing_adjacency":
                    request["adjacencies"].pop()
                elif case == "extra_adjacency":
                    request["adjacencies"].append(request["adjacencies"][0])
                elif case == "missing_record":
                    request["run_provenance"].pop()
                elif case.startswith("reorder_"):
                    key = "adjacencies" if case == "reorder_adjacencies" else "run_provenance"
                    request[key].reverse()
                elif case == "adjacency_hash":
                    request["verify_raw_hashes"] = True
                    Path(request["adjacencies"][0]).write_bytes(b"> altered\n")
                else:
                    path = Path(request["run_provenance"][0])
                    record = WDL.read_json(path)
                    key, value = {"wrong_seed": ("seed", 2), "failed_seed": ("returncode", 1),
                        "runtime": ("runtime", {}), "input_hash": ("input_sha256", {}),
                        "settings_hash": ("prepared_settings_sha256", "different-prepared-settings")}[case]
                    record[key] = value
                    path.write_text(json.dumps(record), encoding="utf-8")
                with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint):
                    with self.assertRaises(ValueError):
                        WDL.consensus(request)
                self.assertFalse(Path("adjacencies").exists())
                self.assertFalse(Path("results").exists())

    def test_consensus_passes_legacy_probability_without_implicit_k(self):
        with work_directory() as root:
            request, fingerprint = self.consensus_fixture(root, legacy=True)
            module = importlib.import_module("SJARACNe.bin.create_consensus_network")
            Path("results").mkdir()
            for filename in ("consensus_network_3col_.txt", "consensus_network_ncol_.txt", "bootstrap_info_.txt", "parameter_info_.txt"):
                (Path("results") / filename).write_text("mock output", encoding="utf-8")
            with mock.patch.object(WDL, "runtime_fingerprint", return_value=fingerprint), \
                    mock.patch.object(module, "create_consensus_network",
                               return_value="results/consensus_network_3col_.txt") as consensus, \
                    mock.patch.object(module, "create_enhanced_consensus_network") as enhance:
                WDL.consensus(request)
            consensus.assert_called_once_with("adjacencies", out_dir="results", p_value=0.01)
            enhance.assert_called_once_with(request["exp_file"], "results/consensus_network_3col_.txt", "results")


if __name__ == "__main__":
    unittest.main()
