"""Regression tests for data-type defaults and resolved workflow requests."""
import io
import json
import unittest
from contextlib import redirect_stdout

import test_workflow_cli
from SJARACNe.workflow_options import resolve_options


# Expected scientific defaults are independent of the packaged JSON.
BULK = {"TF": (0.001, 15, 0.05), "SIG": (0.001, 15, 0.05)}
METACELL = {"TF": (0.005, 10, 0.05), "SIG": (0.01, 10, 0.075)}
FIELDS = ("p_value_bootstrap", "min_recurrence", "dpi_offset")


class TestDataTypeProfiles(unittest.TestCase):
    def test_omitted_and_null_data_type_preserve_bulk_defaults(self):
        for network, expected in BULK.items():
            with self.subTest(network=network):
                request = {"network_type": network}
                bulk = resolve_options(dict(request, data_type="bulk"), 125)
                self.assertEqual(bulk["data_type"], "bulk")
                self.assertEqual(tuple(bulk[k] for k in FIELDS), expected)
                self.assertEqual(resolve_options(request, 125), bulk)
                self.assertEqual(resolve_options(dict(request, data_type=None), 125), bulk)

    def test_metacell_defaults_keep_the_same_inference_method(self):
        for network, expected in METACELL.items():
            with self.subTest(network=network):
                settings = resolve_options({"network_type": network, "data_type": "metacell"}, 106)
                self.assertEqual(tuple(settings[k] for k in FIELDS), expected)
                self.assertEqual(settings["profile"], "current")
                self.assertEqual(settings["data_type"], "metacell")
                self.assertEqual(settings["bootstrap_num"], 100)
                self.assertEqual(settings["sampling_method"], "without-replacement")
                self.assertEqual(settings["subsample_spec"], "80%")
                self.assertEqual(settings["depth"], 40)
                self.assertEqual(settings["apmi_null_model"], "pchip")
                self.assertEqual(settings["consensus_order"], "consensus-first")
                self.assertTrue(settings["dynamic_dpi"])
                self.assertEqual(resolve_options(settings, 106), settings)

    def test_workflow_help_lists_all_four_defaults(self):
        parser = test_workflow_cli.CLI.build_parser()
        for command in ("local", "run"):
            output = io.StringIO()
            with self.subTest(command=command), redirect_stdout(output), self.assertRaises(SystemExit) as result:
                parser.parse_args([command, "--help"])
            self.assertEqual(result.exception.code, 0)
            rows = [line.split() for line in output.getvalue().splitlines()]
            for data_type, profiles in (("bulk", BULK), ("metacell", METACELL)):
                for network, expected in profiles.items():
                    self.assertIn([data_type, network, *map(str, expected)], rows)

    def test_individual_overrides_preserve_other_metacell_tf_defaults(self):
        parser = test_workflow_cli.CLI.build_parser()
        base = ["local", "-e", "expression.exp", "-g", "hubs.txt", "-o", "out",
                "--network-type", "TF", "--data-type", "metacell"]
        for flag, value, expected in (("-pb", "0.002", (0.002, 10, 0.05)),
                                      ("-k", "15", (0.005, 15, 0.05)),
                                      ("--dpi-offset", "0", (0.005, 10, 0.0))):
            with self.subTest(flag=flag):
                args = parser.parse_args(base + [flag, value])
                options = resolve_options(test_workflow_cli.CLI.science_request(args), 125)
                self.assertEqual(tuple(options[k] for k in FIELDS), expected)

    def test_cli_overrides_take_precedence(self):
        parser = test_workflow_cli.CLI.build_parser()
        args = parser.parse_args(["local", "-e", "expression.exp", "-g", "hubs.txt", "-o", "out",
                                  "--network-type", "SIG", "--data-type", "metacell",
                                  "-pb", "0.001", "--min-recurrence", "7", "--dpi-offset", "0"])
        options = resolve_options(test_workflow_cli.CLI.science_request(args), 125)
        self.assertEqual(tuple(options[k] for k in FIELDS), (0.001, 7, 0.0))

    def test_fixed_tolerance_does_not_inherit_a_dynamic_offset(self):
        options = resolve_options({"data_type": "metacell", "network_type": "TF", "tolerance": 0.1}, 125)
        self.assertFalse(options["dynamic_dpi"])
        self.assertEqual(options["tolerance"], 0.1)
        self.assertNotIn("dpi_offset", options)

    def test_validate_resample_count_after_selecting_defaults(self):
        request = {"data_type": "metacell", "network_type": "TF", "bootstrap_num": 10}
        self.assertEqual(resolve_options(request, 125)["min_recurrence"], 10)
        with self.assertRaises(ValueError):
            resolve_options(dict(request, bootstrap_num=9), 125)

    def test_legacy_compatibility_and_invalid_combinations(self):
        legacy = resolve_options({"profile": "legacy"}, 125)
        self.assertEqual(legacy["p_value_bootstrap"], 1e-7)
        self.assertEqual(legacy["p_value_consensus"], 1e-5)
        self.assertIsNone(legacy["min_recurrence"])
        for request in ({"data_type": "metacell", "network_type": "TF", "profile": "legacy"},
                        {"data_type": "unknown", "network_type": "TF"},
                        {"data_type": "metacell"}):
            with self.subTest(request=request), self.assertRaises(ValueError):
                resolve_options(request, 125)

    def test_profile_settings_reach_both_engines_and_manifest(self):
        # Exercise the same CLI and fake workflow boundaries as the engine tests.
        fixture = test_workflow_cli.TestWorkflowCli()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        for engine, command in (("sprocket", "local"), ("cwl", "run")):
            for data_type, profiles in (("bulk", BULK), ("metacell", METACELL)):
                for network, expected in profiles.items():
                    with self.subTest(engine=engine, data_type=data_type, network=network):
                        self.check_profile(fixture, engine, command, data_type, network, expected)

    def check_profile(self, fixture, engine, command, data_type, network, expected):
        fixture.output = fixture.root / (engine + data_type + network)
        arguments = [command, "--engine", engine, "--no-network-qc", "--network-type", network,
                     "--data-type", data_type, "-e", str(fixture.expression),
                     "-g", str(fixture.hubs), "-o", str(fixture.output)]
        result, _ = fixture.invoke(arguments)
        self.assertEqual(result, 0)
        job = fixture.read_job()
        record = json.loads((fixture.output / "sjaracne_run.json").read_text(encoding="utf-8"))
        options = record["scientific_options"]
        self.assertEqual(options["data_type"], data_type)
        self.assertEqual(options["network_type"], network)
        self.assertEqual(tuple(options[k] for k in FIELDS), expected)
        for key in ("data_type", "network_type", *FIELDS):
            sent = job["SJARACNe." + key] if engine == "sprocket" else job["scientific_options"][key]
            self.assertEqual(sent, options[key])
