"""Default CLI adapter contracts without requiring either external engine."""
from contextlib import ExitStack
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock


CLI = importlib.import_module("SJARACNe.sjaracne")


class TestWorkflowCli(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.expression = self.root / "expression with space;literal.exp"
        self.hubs = self.root / "SIG_named_hubs.txt"
        header = "isoformId\tgeneSymbol\t" + "\t".join("s%d" % n for n in range(100))
        self.expression.write_text(header + "\nA\tAlpha\t" + "\t".join(str(n) for n in range(100))
                                   + "\nB\tBeta\t" + "\t".join(str(99-n) for n in range(100)) + "\n", encoding="utf-8")
        self.hubs.write_text("A\n", encoding="utf-8")
        self.output = self.root / "output with space"
        self.base = ["local", "--network-type", "TF", "-e", str(self.expression), "-g", str(self.hubs), "-o", str(self.output)]

    def invoke(self, arguments=None, callback=None, tool=None):
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(CLI, "runtime_fingerprint", return_value={"frozen": "runtime"}))
            stack.enter_context(mock.patch.object(CLI, "require_tool", side_effect=tool or (lambda value: value)))
            stack.enter_context(mock.patch.object(CLI, "check_sprocket_version", return_value="sprocket v0.32.0"))
            launch = stack.enter_context(mock.patch.object(CLI, "run_shell_command_call", side_effect=callback or self.fake_engine))
            result = CLI.main(self.base if arguments is None else arguments)
        return result, launch

    def fake_final_outputs(self, folder, prefix=""):
        filenames = CLI.FINAL_OUTPUTS
        if self.read_job().get(prefix + "network_qc"):
            filenames = filenames | CLI.NETWORK_QC_OUTPUTS
        qc_content = {
            "network_qc_html": "<!doctype html><title>Network QC</title>\n",
            "network_qc_summary": "metric\tvalue\nnodes\t2\n",
            "network_qc_drivers": (
                "driver\ttarget_count\tbetweenness\tgeneSymbol\tincoming_edges\ttotal_edges\n"
                "A\t1\tNA\tAlpha\t0\t1\n"
            ),
        }
        values = {}
        for key, filename in filenames.items():
            path = folder / filename
            path.write_text(qc_content.get(key, "scientific output: " + key + "\n"), encoding="utf-8")
            values[prefix + key] = str(path)
        return values

    def fake_engine(self, command):
        manifest = json.loads((self.output / "sjaracne_run.json").read_text())
        in_memory = manifest["in_memory_consensus"]
        verify_hashes = manifest["verify_raw_hashes"]
        verification_method = "sha256" if verify_hashes else ("not-applicable" if in_memory else "not-reverified")
        if "--output-dir" not in command:
            output = Path(command[command.index("--outdir") + 1])
            output.mkdir(parents=True, exist_ok=True)
            self.fake_final_outputs(output)
            if manifest['scientific_options']['consensus_order'] == 'consensus-first':
                for name in ('consensus.native.stdout.txt', 'consensus.native.stderr.txt'):
                    (output / name).write_text('', encoding='utf-8')
                prepared = output / 'parameters.json'
                prepared.write_text(json.dumps({'schema': CLI.PARAMETER_SCHEMA,
                    'runtime': manifest['runtime'], 'parameters': manifest['scientific_options'],
                    'mi_backend': manifest['mi_backend'],
                    'in_memory_consensus': in_memory,
                    'input_sha256': manifest['original_input_sha256'],
                    'original_input_sha256': manifest['original_input_sha256']}), encoding='utf-8')
                (output / 'consensus_provenance.json').write_text(json.dumps({
                    'schema': 'sjaracne-consensus-v1', 'returncode': 0,
                    'runtime': manifest['runtime'], 'parameters': manifest['scientific_options'],
                    'mi_backend': manifest['mi_backend'],
                    'in_memory_consensus': in_memory,
                    'prepared_settings_sha256': CLI.sha256(prepared),
                    'input_sha256': manifest['original_input_sha256'],
                    'raw_hash_verification': {'requested': verify_hashes, 'performed': verify_hashes,
                        'method': verification_method},
                    'output_sha256': {name: CLI.sha256(output / name) for name in CLI.FINAL_OUTPUTS.values()}
                }), encoding='utf-8')
            return 0
        engine_root = Path(command[command.index("--output-dir") + 1])
        run = engine_root / "runs/SJARACNe/2026-test-run"
        run.mkdir(parents=True)
        values = self.fake_final_outputs(run, prefix="SJARACNe.")
        if in_memory:
            values["SJARACNe.adjacencies"] = []
        prepared = run / "parameters.json"
        prepared.write_text(json.dumps({"schema": CLI.PARAMETER_SCHEMA,
            "runtime": manifest["runtime"], "parameters": manifest["scientific_options"],
            "mi_backend": manifest["mi_backend"],
            "in_memory_consensus": in_memory,
            "input_sha256": manifest["original_input_sha256"],
            "original_input_sha256": manifest["original_input_sha256"]}), encoding="utf-8")
        values["SJARACNe.parameters"] = str(prepared)
        evidence = run / 'consensus_provenance.json'
        evidence.write_text(json.dumps({'schema': 'sjaracne-consensus-v1', 'returncode': 0,
            'runtime': manifest['runtime'], 'parameters': manifest['scientific_options'],
            'mi_backend': manifest['mi_backend'],
            'in_memory_consensus': in_memory,
            'prepared_settings_sha256': CLI.sha256(prepared),
            'input_sha256': manifest['original_input_sha256'],
            'raw_hash_verification': {'requested': verify_hashes, 'performed': verify_hashes,
                'method': verification_method},
            'output_sha256': {name: CLI.sha256(run / name) for name in CLI.FINAL_OUTPUTS.values()}}), encoding='utf-8')
        values['SJARACNe.consensus_provenance'] = str(evidence)
        (run / "outputs.json").write_text(json.dumps(values), encoding="utf-8")
        return 0

    def read_job(self):
        return json.loads((self.output / "sjaracne_workflow.yml").read_text(encoding="utf-8"))

    def test_default_routes_sprocket_with_pchip_dynamic_and_tf_probability(self):
        result, launch = self.invoke()
        self.assertEqual(result, 0)
        command = launch.call_args.args[0]
        self.assertIsInstance(command, list)
        self.assertEqual(command[0], "sprocket")
        self.assertNotIn("cwltool", command)
        job = self.read_job()
        for key, value in {"profile": "current", "network_type": "TF", "apmi_null_model": "pchip",
                           "p_value_bootstrap": 0.001, "dynamic_dpi": True,
                           "subsample_spec": "80%", "min_recurrence": 15, "dpi_offset": 0.05}.items():
            self.assertEqual(job["SJARACNe." + key], value)
        self.assertEqual(job["SJARACNe.exp_file"], str(self.expression))
        self.assertIs(job["SJARACNe.write_raw_graphs"], False)
        self.assertEqual(job["SJARACNe.consensus_workers"], 4)
        self.assertIn("cpu = 4", (self.output / "sprocket.toml").read_text())
        record = json.loads((self.output / "sjaracne_run.json").read_text())
        self.assertEqual(record["state"], "complete")
        self.assertEqual(record["engine"], "sprocket")
        self.assertEqual(record["mi_backend"], "cpu")
        self.assertNotIn("SJARACNe.cuda_seeds_per_task", job)
        for filename in CLI.FINAL_OUTPUTS.values():
            self.assertTrue((self.output / filename).is_file())
        self.assertLessEqual(CLI.FINAL_OUTPUTS.keys(), record["published_outputs"].keys())

    def test_cuda_backend_is_forwarded_and_scatter_is_serial_in_both_engines(self):
        variables = mock.patch.dict(CLI.os.environ, {"CUDA_VISIBLE_DEVICES": "0"})
        variables.start()
        self.addCleanup(variables.stop)
        for engine in ("sprocket", "cwl"):
            with self.subTest(engine=engine), mock.patch.object(CLI, "check_cuda", return_value="NVIDIA test GPU") as probe:
                self.output = self.root / engine
                result, launch = self.invoke(self.base[:-1] + [str(self.output), "--engine", engine,
                                                             "--mi-backend", "cuda", "--no-network-qc"])
                self.assertEqual(result, 0)
                probe.assert_called_once_with()
                manifest = json.loads((self.output / "sjaracne_run.json").read_text())
                self.assertEqual(manifest["mi_backend"], "cuda")
                self.assertEqual(manifest["cuda_device"], "NVIDIA test GPU")
                self.assertIs(manifest["in_memory_consensus"], True)
                self.assertEqual(manifest["consensus_workers"], 1)
                self.assertNotIn("mi_backend", manifest["scientific_options"])
                if engine == "sprocket":
                    self.assertEqual(self.read_job()["SJARACNe.mi_backend"], "cuda")
                    self.assertEqual(self.read_job()["SJARACNe.cuda_seeds_per_task"], 10)
                    self.assertEqual(manifest["cuda_seeds_per_task"], 10)
                    self.assertIn("concurrency = 1", (self.output / "sprocket.toml").read_text())
                else:
                    self.assertEqual(self.read_job()["mi_backend"], "cuda")
                    self.assertNotIn("cuda_seeds_per_task", self.read_job())
                    command = launch.call_args.args[0]
                    self.assertNotIn("--parallel", command)
                    preserved = [value for flag, value in zip(command, command[1:]) if flag == "--preserve-environment"]
                    self.assertIn("CUDA_VISIBLE_DEVICES", preserved)

    def test_cuda_batch_size_one_uses_the_single_seed_workflow(self):
        with mock.patch.object(CLI, "check_cuda", return_value="NVIDIA test GPU"):
            result, _ = self.invoke(self.base + ["--mi-backend", "cuda", "--cuda-seeds-per-task", "1",
                                                "--no-network-qc"])
        self.assertEqual(result, 0)
        self.assertEqual(self.read_job()["SJARACNe.cuda_seeds_per_task"], 1)

    def test_cpu_and_cwl_reject_cuda_batch_size(self):
        for options in ((), ("--engine", "cwl", "--mi-backend", "cuda")):
            with self.subTest(options=options):
                with self.assertRaises(SystemExit):
                    self.invoke(self.base + ["--cuda-seeds-per-task", "10", "--no-network-qc", *options])
                self.assertFalse(self.output.exists())

    def test_in_memory_cuda_consensus_rejects_incompatible_options_before_launch(self):
        cases = (
            ((), "requires Sprocket with --mi-backend cuda"),
            (("--engine", "cwl", "--mi-backend", "cuda"), "requires Sprocket with --mi-backend cuda"),
            (("--mi-backend", "cuda", "--verify-raw-hashes"), "requires raw adjacency files"),
            (("--mi-backend", "cuda", "--write-raw-graphs"), "conflicts with"),
        )
        for options, error in cases:
            with self.subTest(options=options), mock.patch.object(CLI, "check_cuda") as probe, \
                    mock.patch.object(CLI.sys, "stderr", io.StringIO()) as stderr:
                with self.assertRaises(SystemExit):
                    self.invoke(self.base + ["--cuda-in-memory-consensus", "--no-network-qc", *options],
                                callback=lambda command: self.fail("engine launched"))
                self.assertIn(error, stderr.getvalue())
                probe.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_cuda_workflow_rejects_unsupported_order_and_scheduler_options_early(self):
        cases = (("--consensus-order", "dpi-first"), ("--jobs", "2"),
                 ("--sprocket-config", "custom.toml"))
        for options in cases:
            with self.subTest(options=options), mock.patch.object(CLI, "check_cuda") as probe:
                with self.assertRaises(SystemExit):
                    self.invoke(self.base + ["--mi-backend", "cuda", "--no-network-qc", *options])
                probe.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_cuda_preflight_failure_never_runs_or_falls_back_to_cpu(self):
        with mock.patch.object(CLI, "check_cuda", side_effect=ValueError("no CUDA device")), \
                mock.patch.object(CLI.sys, "stderr", io.StringIO()) as stderr:
            with self.assertRaises(SystemExit):
                self.invoke(self.base + ["--mi-backend", "cuda", "--no-network-qc"],
                            callback=lambda command: self.fail("engine launched"))
            self.assertIn("no CUDA device", stderr.getvalue())
            self.assertFalse(self.output.exists())

    def test_qc_defaults_on_and_can_be_disabled_for_both_engines(self):
        for engine, order in (("sprocket", "consensus-first"), ("cwl", "consensus-first"), ("cwl", "dpi-first")):
            for enabled in (True, False):
                with self.subTest(engine=engine, order=order, enabled=enabled):
                    self.output = self.root / f"qc_{engine}_{order}_{enabled}"
                    arguments = self.base[:-1] + [
                        str(self.output), "--engine", engine, "--consensus-order", order,
                    ]
                    if not enabled:
                        arguments.append("--no-network-qc")
                    result, _ = self.invoke(arguments)
                    self.assertEqual(result, 0)

                    key = "SJARACNe.network_qc" if engine == "sprocket" else "network_qc"
                    self.assertIs(self.read_job()[key], enabled)
                    record = json.loads((self.output / "sjaracne_run.json").read_text())
                    self.assertEqual(record["state"], "complete")
                    self.assertIs(record["network_qc"], enabled)
                    self.assertNotIn("network_qc", record["scientific_options"])

                    expected_outputs = CLI.FINAL_OUTPUTS | CLI.NETWORK_QC_OUTPUTS if enabled else CLI.FINAL_OUTPUTS
                    self.assertEqual(record["published_outputs"], {
                        name: {"path": str(self.output / filename), "sha256": CLI.sha256(self.output / filename)}
                        for name, filename in expected_outputs.items()
                    })
                    for filename in CLI.NETWORK_QC_OUTPUTS.values():
                        self.assertEqual((self.output / filename).exists(), enabled)

    def test_missing_qc_dependencies_are_checked_only_when_qc_is_enabled(self):
        diagnostic = io.StringIO()
        with mock.patch.object(CLI, "find_spec", return_value=None) as find_spec, \
                mock.patch.object(CLI.sys, "stderr", diagnostic):
            with self.assertRaises(SystemExit):
                self.invoke()
            find_spec.assert_has_calls([mock.call("numba"), mock.call("plotly")], any_order=True)
            self.assertIn("numba", diagnostic.getvalue())
            self.assertIn("plotly", diagnostic.getvalue())
            self.assertFalse(self.output.exists())

            find_spec.reset_mock()
            result, _ = self.invoke(self.base + ["--no-network-qc"])
            self.assertEqual(result, 0)
            find_spec.assert_not_called()

    def test_raw_hash_verification_defaults_off_outside_scientific_options(self):
        self.invoke()
        job = self.read_job()
        record = json.loads((self.output / "sjaracne_run.json").read_text())
        self.assertIs(job["SJARACNe.verify_raw_hashes"], False)
        self.assertIs(record["verify_raw_hashes"], False)
        self.assertNotIn("verify_raw_hashes", record["scientific_options"])
        self.assertNotIn("verify_raw_hashes", CLI.SCIENTIFIC_FIELDS)

    def test_raw_hash_verification_opt_in_reaches_both_native_workflow_engines(self):
        for engine in ("sprocket", "cwl"):
            with self.subTest(engine=engine):
                self.output = self.root / ("verified_" + engine)
                arguments = self.base.copy()
                arguments[arguments.index("-o") + 1] = str(self.output)
                self.invoke(arguments + ["--engine", engine, "--verify-raw-hashes"])
                job = self.read_job()
                prefix = "SJARACNe." if engine == "sprocket" else ""
                self.assertIs(job[prefix + "verify_raw_hashes"], True)
                self.assertIs(job[prefix + "write_raw_graphs"], True)
                record = json.loads((self.output / "sjaracne_run.json").read_text())
                self.assertIs(record["verify_raw_hashes"], True)
                self.assertNotIn("verify_raw_hashes", record["scientific_options"])

    def test_raw_graph_opt_in_preserves_scratch_selection(self):
        scratch = self.root / "raw graph scratch"
        for engine in ("sprocket", "cwl"):
            with self.subTest(engine=engine):
                self.output = self.root / engine
                self.invoke(self.base[:-1] + [str(self.output), "--engine", engine, "--no-network-qc",
                                             "--write-raw-graphs", "-tmp", str(scratch)])
                prefix = "SJARACNe." if engine == "sprocket" else ""
                self.assertIs(self.read_job()[prefix + "write_raw_graphs"], True)
                record = json.loads((self.output / "sjaracne_run.json").read_text())
                self.assertIs(record["in_memory_consensus"], False)
                self.assertIs(record["write_raw_graphs"], True)
                self.assertTrue(Path(record["engine_output_dir"]).is_relative_to(scratch))

    def test_collector_limits_workers_to_local_memory_budget(self):
        self.invoke(self.base + ["--jobs", "8", "--memory", "8 GiB", "--no-network-qc"])
        self.assertEqual(self.read_job()["SJARACNe.consensus_workers"], 2)

    def test_wdl_dpi_first_accepts_hash_verification_but_legacy_cwl_rejects_it(self):
        self.invoke(self.base + ["--consensus-order", "dpi-first", "--verify-raw-hashes"])
        self.assertIs(self.read_job()["SJARACNe.verify_raw_hashes"], True)
        self.output = self.root / "unsupported_cwl"
        arguments = self.base.copy()
        arguments[arguments.index("-o") + 1] = str(self.output)
        with self.assertRaises(SystemExit):
            self.invoke(arguments + ["--engine", "cwl", "--consensus-order", "dpi-first",
                                     "--verify-raw-hashes"])
        self.assertFalse(self.output.exists())

    def test_verification_flag_does_not_accept_a_string_boolean(self):
        with self.assertRaises(SystemExit):
            self.invoke(self.base + ["--verify-raw-hashes", "false"])
        self.assertFalse(self.output.exists())

    def test_raw_hash_policy_must_match_before_any_final_publication(self):
        for engine in ("sprocket", "cwl"):
            for enabled in (False, True):
                for mutation in ("missing", "requested", "performed", "method", "integer_boolean"):
                    with self.subTest(engine=engine, enabled=enabled, mutation=mutation):
                        self.output = self.root / ("policy_%s_%s_%s" % (engine, enabled, mutation))
                        arguments = self.base.copy()
                        arguments[arguments.index("-o") + 1] = str(self.output)
                        arguments += ["--engine", engine]
                        if enabled:
                            arguments += ["--verify-raw-hashes"]

                        def mutate(command):
                            self.fake_engine(command)
                            if "--output-dir" in command:
                                folder = Path(command[command.index("--output-dir") + 1]) / "runs/SJARACNe/2026-test-run"
                            else:
                                folder = Path(command[command.index("--outdir") + 1])
                            path = folder / "consensus_provenance.json"
                            receipt = json.loads(path.read_text())
                            if mutation == "missing":
                                del receipt["raw_hash_verification"]
                            elif mutation in ("requested", "performed"):
                                receipt["raw_hash_verification"][mutation] = not enabled
                            elif mutation == "method":
                                receipt["raw_hash_verification"]["method"] = "different"
                            else:
                                receipt["raw_hash_verification"]["requested"] = int(enabled)
                            path.write_text(json.dumps(receipt))

                        with self.assertRaises(SystemExit):
                            self.invoke(arguments, callback=mutate)
                        self.assertFalse((self.output / "consensus_network_ncol_.txt").exists())
                        self.assertEqual(json.loads((self.output / "sjaracne_run.json").read_text())["state"], "failed")

    def test_non_boolean_expected_verification_policy_is_rejected(self):
        for invalid in (0, 1, "false", {}, []):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Boolean"):
                CLI.checked_consensus_provenance("absent.json", {}, {}, "absent-settings.json",
                                                 expected_verify_raw_hashes=invalid)

    def test_explicit_smaller_k_remains_supported(self):
        self.invoke(self.base + ["-n", "6", "-k", "6"])
        self.assertEqual(self.read_job()["SJARACNe.min_recurrence"], 6)
        self.assertEqual(self.read_job()["SJARACNe.bootstrap_num"], 6)

    def test_default_tf_k15_rejects_fewer_resamples_before_launch(self):
        with mock.patch.object(CLI, "run_shell_command_call") as launch:
            with self.assertRaises(SystemExit):
                CLI.main(self.base + ["-n", "14"])
        launch.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_sig_probability_and_explicit_override(self):
        arguments = self.base.copy()
        arguments[arguments.index("TF")] = "SIG"
        self.invoke(arguments + ["-pb", "0.002"])
        self.assertEqual(self.read_job()["SJARACNe.p_value_bootstrap"], 0.002)
        self.assertEqual(self.read_job()["SJARACNe.network_type"], "SIG")

    def test_network_type_remains_required_with_explicit_probability(self):
        arguments = [item for n, item in enumerate(self.base) if n not in (1, 2)] + ["-pb", "0.001"]
        with self.assertRaises(SystemExit):
            self.invoke(arguments)
        self.assertFalse(self.output.exists())

    def test_omitted_subcommand_is_local_and_serial_means_one_task(self):
        self.invoke(self.base[1:] + ["--serial"])
        text = (self.output / "sprocket.toml").read_text()
        self.assertIn("cpu = 1", text)
        self.assertIn("concurrency = 1", text)

    def test_explicit_cwl_is_execution_choice_not_legacy_science(self):
        _, launch = self.invoke(self.base + ["--engine", "cwl"])
        self.assertEqual(launch.call_args.args[0][0], "cwltool")
        job = self.read_job()
        self.assertEqual(job["scientific_options"]["apmi_null_model"], "pchip")
        self.assertTrue(job["scientific_options"]["dynamic_dpi"])
        self.assertEqual(job["scientific_options"]["p_value_bootstrap"], 0.001)
        self.assertEqual(job["scientific_options"]["consensus_order"], "consensus-first")
        self.assertIn("consensus_before_dpi.cwl", launch.call_args.args[0][-2])
        self.assertIs(job["verify_raw_hashes"], False)

    def test_legacy_profile_defaults_restore_replacement_affine_strict_and_pc(self):
        arguments = self.base.copy()
        del arguments[1:3]
        self.invoke(arguments + ["--profile", "legacy", "--engine", "cwl"])
        job = self.read_job()
        self.assertEqual(job["sample_number"], 1)
        self.assertIsNone(job["subsample_spec"])
        self.assertIsNone(job["apmi_null_model"])
        self.assertFalse(job["dynamic_dpi"])
        self.assertEqual(job["tolerance"], 0)
        self.assertEqual(job["p_value_bootstrap"], 1e-7)
        self.assertEqual(job["p_value_consensus"], 1e-5)
        self.assertNotIn("min_recurrence", job)
        self.assertNotIn("verify_raw_hashes", job)

    def test_native_cwl_reuses_scratch_parent_with_fresh_owned_children(self):
        scratch = self.root / "shared scratch"
        scratch.mkdir()
        sibling = scratch / "keep.txt"
        sibling.write_text("user data", encoding="utf-8")
        self.invoke(self.base + ["--engine", "cwl", "-tmp", str(scratch)])
        first = json.loads((self.output / "sjaracne_run.json").read_text())
        self.output = self.root / "second output"
        self.base[-1] = str(self.output)
        self.invoke(self.base + ["--engine", "cwl", "-tmp", str(scratch)])
        second = json.loads((self.output / "sjaracne_run.json").read_text())
        self.assertNotEqual(first["engine_work_dir"], second["engine_work_dir"])
        for record in (first, second):
            self.assertEqual(Path(record["engine_work_dir"]).parent, scratch)
            self.assertEqual(Path(record["engine_output_dir"]).parent, Path(record["engine_work_dir"]))
        self.assertEqual(sibling.read_text(), "user data")

    def test_fixed_tolerance_is_explicit_default_override(self):
        self.invoke(self.base + ["--engine", "cwl", "--tolerance", "0.2"])
        self.assertFalse(self.read_job()["scientific_options"]["dynamic_dpi"])
        self.assertEqual(self.read_job()["scientific_options"]["tolerance"], 0.2)

    def test_missing_engine_fails_before_output_without_fallback(self):
        def missing(value):
            raise ValueError("Required executable not found: " + value)
        with self.assertRaises(SystemExit):
            self.invoke(tool=missing)
        self.assertFalse(self.output.exists())

    def test_help_advertises_local_workflow_and_standalone_qc(self):
        help_text = CLI.build_parser().format_help()
        self.assertIn('local', help_text)
        self.assertIn('run', help_text)
        self.assertIn('qc', help_text)
        self.assertNotRegex(help_text, r'\blsf\b')

    def test_retired_lsf_route_fails_before_dependencies_or_outputs(self):
        diagnostic = io.StringIO()
        with mock.patch.object(CLI, 'require_tool') as require_tool, \
                mock.patch.object(CLI, 'runtime_fingerprint') as runtime, \
                mock.patch.object(CLI, 'run_shell_command_call') as launch, \
                mock.patch.object(CLI.sys, 'stderr', diagnostic):
            with self.assertRaises(SystemExit) as result:
                CLI.main(['lsf'] + self.base[1:] + ['--profile', 'legacy'])
        self.assertEqual(result.exception.code, 2)
        self.assertIn('removed', diagnostic.getvalue().lower())
        require_tool.assert_not_called()
        runtime.assert_not_called()
        launch.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_retired_scheduler_flags_are_not_local_options(self):
        for flag in ('-j', '--config-json'):
            with self.subTest(flag=flag), mock.patch.object(CLI, 'require_tool') as require_tool, \
                    mock.patch.object(CLI, 'run_shell_command_call') as launch, \
                    mock.patch.object(CLI.sys, 'stderr', io.StringIO()):
                with self.assertRaises(SystemExit):
                    CLI.main(self.base + [flag, 'scheduler.json'])
                require_tool.assert_not_called()
                launch.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_cwl_rejects_explicit_job_limit_instead_of_ignoring_it(self):
        with self.assertRaises(SystemExit):
            self.invoke(self.base + ["--engine", "cwl", "--jobs", "2"])
        self.assertFalse(self.output.exists())

    def test_nonempty_output_is_never_clobbered(self):
        self.output.mkdir()
        keep = self.output / "keep.txt"
        keep.write_text("user data")
        with self.assertRaises(SystemExit):
            self.invoke()
        self.assertEqual(keep.read_text(), "user data")
        self.assertEqual(list(self.output.iterdir()), [keep])

    def test_conflicting_dynamic_fixed_or_legacy_modern_inputs_fail_before_output(self):
        cases = (["--dynamic-dpi", "--tolerance", "0"], ["--profile", "legacy", "-M", "pchip"],
                 ["--fixed-dpi", "--dpi-slope", "0.05"], ["--memory", "1 GiB"],
                 ["--sprocket-config", "anything.toml", "--jobs", "2"])
        for extra in cases:
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.invoke(self.base + extra)
            self.assertFalse(self.output.exists())

    def test_failed_engine_records_failure_and_retains_evidence(self):
        def failure(command):
            raise subprocess.CalledProcessError(7, command)
        with self.assertRaises(SystemExit):
            self.invoke(callback=failure)
        record = json.loads((self.output / "sjaracne_run.json").read_text())
        self.assertEqual(record["state"], "failed")
        self.assertIn("returned non-zero exit status 7", record["error"])
        self.assertTrue((self.output / "sjaracne_workflow.yml").is_file())

    def test_success_exit_without_all_cwl_outputs_is_a_failed_workflow(self):
        with self.assertRaises(SystemExit):
            self.invoke(self.base + ["--engine", "cwl"], callback=lambda command: 0)
        record = json.loads((self.output / "sjaracne_run.json").read_text())
        self.assertEqual(record["state"], "failed")
        self.assertIn("required final output", record["error"])

    def test_execution_path_prefers_fingerprinted_package_native_binary(self):
        environment = CLI.execution_env()
        entries = environment["PATH"].split(CLI.os.pathsep)
        self.assertEqual(entries[0], str(CLI.PACKAGE / "bin"))
        self.assertEqual(entries[1], str(Path(CLI.sys.executable).parent))

    def test_output_evidence_cannot_point_outside_fresh_engine_tree(self):
        def escape(command):
            self.fake_engine(command)
            engine_root = Path(command[command.index("--output-dir") + 1])
            outputs = engine_root / "runs/SJARACNe/2026-test-run/outputs.json"
            values = json.loads(outputs.read_text())
            values["SJARACNe.out_dir"] = str(self.expression)
            outputs.write_text(json.dumps(values))
        with self.assertRaises(SystemExit):
            self.invoke(callback=escape)
        self.assertFalse((self.output / "consensus_network_ncol_.txt").exists())
        self.assertEqual(json.loads((self.output / "sjaracne_run.json").read_text())["state"], "failed")

    def test_foreign_runtime_or_different_options_are_rejected_before_publication(self):
        for field in ("runtime", "parameters"):
            with self.subTest(field=field):
                output = self.root / ("out_" + field)
                self.output = output
                arguments = self.base.copy()
                arguments[arguments.index("-o") + 1] = str(output)
                def mutate(command):
                    self.fake_engine(command)
                    engine_root = Path(command[command.index("--output-dir") + 1])
                    prepared = engine_root / "runs/SJARACNe/2026-test-run/parameters.json"
                    values = json.loads(prepared.read_text())
                    values[field] = {"foreign": True}
                    prepared.write_text(json.dumps(values))
                with self.assertRaises(SystemExit):
                    self.invoke(arguments, callback=mutate)
                self.assertFalse((output / "consensus_network_ncol_.txt").exists())

    def test_sprocket_rejects_crossdataset_prepared_or_receipt_before_publication(self):
        for field in ("prepared_settings_sha256", "input_sha256", "original_input_sha256"):
            with self.subTest(field=field):
                self.output = self.root / ("foreign_" + field)
                arguments = self.base.copy()
                arguments[arguments.index("-o") + 1] = str(self.output)
                def mutate(command):
                    self.fake_engine(command)
                    folder = Path(command[command.index("--output-dir") + 1]) / "runs/SJARACNe/2026-test-run"
                    path = folder / "consensus_provenance.json"
                    receipt = json.loads(path.read_text())
                    if field == "original_input_sha256":
                        prepared = folder / "parameters.json"
                        value = json.loads(prepared.read_text())
                        value[field] = {"foreign": "dataset"}
                        prepared.write_text(json.dumps(value))
                        receipt["prepared_settings_sha256"] = CLI.sha256(prepared)
                    else:
                        receipt[field] = {"foreign": "dataset"} if field == "input_sha256" else "foreign-settings"
                    path.write_text(json.dumps(receipt))
                with self.assertRaises(SystemExit):
                    self.invoke(arguments, callback=mutate)
                self.assertFalse((self.output / "consensus_network_ncol_.txt").exists())

    def test_scratch_parent_contents_survive_and_execution_uses_new_child(self):
        scratch = self.root / "scratch with spaces"
        scratch.mkdir()
        keep = scratch / "keep"
        keep.write_text("unchanged")
        with mock.patch.dict(os.environ, {"HOME": str(self.root), "USERPROFILE": str(self.root)}):
            result, launch = self.invoke(self.base + ["--no-network-qc", "-tmp", "~/scratch with spaces"])
        self.assertEqual(result, 0)
        record = json.loads((self.output / "sjaracne_run.json").read_text())
        engine_output = Path(record["engine_output_dir"])
        self.assertEqual(engine_output.parent, scratch)
        self.assertTrue(engine_output.name.startswith("sjaracne-sprocket-"))
        command = launch.call_args.args[0]
        self.assertEqual(Path(command[command.index("--output-dir") + 1]), engine_output)
        for filename in CLI.FINAL_OUTPUTS.values():
            self.assertTrue((self.output / filename).is_file(), filename)
        self.assertEqual(keep.read_text(), "unchanged")

    def test_version_mismatch_and_missing_tool_are_clear_errors(self):
        with mock.patch.object(CLI.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "sprocket v0.31.0", "")):
            with self.assertRaisesRegex(ValueError, "tested with Sprocket 0.32.0"):
                CLI.check_sprocket_version("sprocket")
        with mock.patch.object(CLI.shutil, "which", return_value=None):
            with self.assertRaisesRegex(ValueError, "no engine fallback"):
                CLI.require_tool("missing-sprocket")


if __name__ == "__main__":
    unittest.main()
