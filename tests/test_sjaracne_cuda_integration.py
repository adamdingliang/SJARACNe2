"""Opt-in native regression for streamed CUDA scoring of selected sources."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from native_test_support import find_native_executable


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "rank_cache"
CUDA_EXE_ENV = "SJARACNE_TEST_CUDA_EXE"


def load_tests(_loader, tests, _pattern):
    # The strict CPU regression runner rejects skipped tests.
    return tests if CUDA_EXE_ENV in os.environ else unittest.TestSuite()


def read_adjacency(path):
    rows, edges = [], {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(">"):
            continue
        source, *pairs = line.split("\t")
        rows.append(source)
        for target, mi in zip(pairs[::2], pairs[1::2]):
            edges[source, target] = float(mi)
    return rows, edges


@unittest.skipUnless(CUDA_EXE_ENV in os.environ, f"set {CUDA_EXE_ENV} to run native CUDA tests")
class TestNativeCudaIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cpu = find_native_executable()
        cls.cuda = find_native_executable(name="sjaracne-cuda.exe", override_env=CUDA_EXE_ENV)
        if cls.cpu is None:
            raise RuntimeError("Build the native CPU executable before running the CUDA parity test.")

    def test_selected_sources_include_targets_and_preserve_empty_rows(self):
        hubs = FIXTURE / "tied_hubs.txt"
        expected_rows = hubs.read_text(encoding="utf-8").splitlines()
        args = [
            "-i", str(FIXTURE / "tied_counts.exp"), "-s", str(hubs), "--raw-mi",
            "-u", "80%", "-S", "17", "-N", "40",
        ]
        with tempfile.TemporaryDirectory() as directory:
            for threshold in ("0.05", "1000"):
                with self.subTest(threshold=threshold):
                    graphs = {}
                    for backend, executable in (("cpu", self.cpu), ("cuda", self.cuda)):
                        output = Path(directory) / f"{backend}-{threshold}.adj"
                        result = subprocess.run(
                            [executable, *args, "--mi-backend", backend, "-t", threshold,
                             "-o", str(output)],
                            capture_output=True, text=True, check=False,
                        )
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        if backend == "cuda":
                            self.assertIn("[MI] CUDA device: ", result.stdout)
                        rows, graphs[backend] = read_adjacency(output)
                        self.assertEqual(rows, expected_rows)

                    cpu, cuda = graphs["cpu"], graphs["cuda"]
                    self.assertEqual(cuda.keys(), cpu.keys())
                    if threshold == "0.05":
                        self.assertTrue(any(target not in expected_rows for _, target in cpu))
                    else:
                        self.assertFalse(cpu)
                    for edge, expected in cpu.items():
                        self.assertAlmostEqual(cuda[edge], expected, delta=1e-5, msg=edge)

    def test_batch_restarts_each_seed_from_pristine_expression(self):
        args = [
            self.cuda, "-i", str(FIXTURE / "tied_counts.exp"),
            "-s", str(FIXTURE / "tied_hubs.txt"), "--raw-mi", "--mi-backend", "cuda",
            "-u", "80%", "-N", "40", "-t", "0.05",
        ]
        with tempfile.TemporaryDirectory() as directory:
            batch = Path(directory) / "batch"
            standalone = Path(directory) / "standalone"
            blocked = Path(directory) / "blocked"
            for output in (batch, standalone, blocked):
                output.mkdir()

            command = [*args, "-S", "17", "--cuda-seed-count", "3", "-o", "TF_run_017.adj"]
            existing = blocked / "TF_run_018.adj"
            existing.write_bytes(b"preserve this file")
            refused = subprocess.run(command, cwd=blocked, capture_output=True, text=True, check=False)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("Refusing to replace existing CUDA batch output", refused.stderr)
            self.assertEqual(existing.read_bytes(), b"preserve this file")
            self.assertFalse((blocked / "TF_run_017.adj").exists())

            result = subprocess.run(command, cwd=batch, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            markers = [line for line in result.stdout.splitlines() if line.startswith("[BATCH]")]
            self.assertEqual(markers, [f"[BATCH] seed={seed}" for seed in range(17, 20)])
            self.assertEqual(result.stdout.count("[MI] CUDA device: "), 3)

            for seed in range(17, 20):
                with self.subTest(seed=seed):
                    name = f"TF_run_{seed:03d}.adj"
                    individual = subprocess.run(
                        [*args, "-S", str(seed), "-o", name], cwd=standalone,
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(individual.returncode, 0, individual.stdout + individual.stderr)
                    self.assertEqual((batch / name).read_bytes(), (standalone / name).read_bytes())

    def test_in_memory_consensus_matches_cuda_graph_replay(self):
        hubs = FIXTURE / "tied_hubs.txt"
        inputs = ["-i", str(FIXTURE / "tied_counts.exp"), "-s", str(hubs), "-l", str(hubs)]
        infer = [*inputs, "--mi-backend", "cuda", "-u", "80%", "-N", "40", "-t", "0.05",
                 "-S", "1", "--cuda-seed-count", "3"]

        def run(command, directory):
            result = subprocess.run(command, cwd=directory, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return result.stdout.splitlines()

        with tempfile.TemporaryDirectory() as directory:
            raw_dir = Path(directory) / "raw"
            collector_dir = Path(directory) / "collector"
            raw_dir.mkdir()
            collector_dir.mkdir()
            run([self.cuda, *infer, "--raw-mi", "-o", "TF_run_001.adj"], raw_dir)
            runs = [raw_dir / f"TF_run_{seed:03d}.adj" for seed in range(1, 4)]
            manifest = raw_dir / "runs.txt"
            manifest.write_text("".join(f"{path.name}\n" for path in runs), encoding="utf-8")
            raw_edges = [read_adjacency(path)[1] for path in runs]
            metadata = tuple(f">  Consensus {name} " for name in (
                "input runs B", "minimum recurrence K", "union edges", "candidate edges",
                "final edges", "source rows H",
            ))
            for epsilon in ("1", "0.25"):
                with self.subTest(epsilon=epsilon):
                    replay = raw_dir / f"consensus-{epsilon}.adj"
                    collected = collector_dir / replay.name
                    settings = ["--min-recurrence", "2", "-e", epsilon]
                    run([self.cpu, *inputs, "--consensus-inputs", str(manifest), *settings,
                         "-o", str(replay)], raw_dir)
                    log = run([self.cuda, *infer, "--cuda-consensus-batch-size", "2", *settings,
                               "-o", str(collected)], collector_dir)
                    self.assertEqual([line for line in log if line.startswith("[COLLECTOR] seed=")], [
                        f"[COLLECTOR] seed={seed} edges={len(edges)}"
                        for seed, edges in enumerate(raw_edges, start=1)
                    ])
                    self.assertEqual([line for line in log if line.startswith("[COLLECTOR] checkpoint=")],
                                     ["[COLLECTOR] checkpoint=2", "[COLLECTOR] checkpoint=3"])

                    # Compare ordered score tokens and consensus counts at both DPI settings.
                    replay_lines = replay.read_text(encoding="utf-8").splitlines()
                    collected_lines = collected.read_text(encoding="utf-8").splitlines()
                    replay_rows = [line for line in replay_lines if line and not line.startswith(">")]
                    self.assertTrue(any("\t" in line for line in replay_rows))
                    self.assertEqual([line for line in collected_lines if line and not line.startswith(">")],
                                     replay_rows)
                    reference_metadata = [line for line in replay_lines if line.startswith(metadata)]
                    self.assertEqual(len(reference_metadata), len(metadata))
                    self.assertEqual([line for line in collected_lines if line.startswith(metadata)],
                                     reference_metadata)

                    if epsilon == "1":
                        scores_by_edge = {}
                        for edges in raw_edges:
                            for edge, mi in edges.items():
                                scores_by_edge.setdefault(edge, []).append(mi)
                        expected = {edge: sum(scores) / len(scores) for edge, scores in scores_by_edge.items()
                                    if len(scores) >= 2}
                        self.assertEqual(read_adjacency(collected)[1], expected)
            self.assertFalse(list(collector_dir.glob("TF_run_*.adj")))

            refused = subprocess.run(
                [self.cuda, *infer, "--raw-mi", "--cuda-consensus-batch-size", "2",
                 "-o", "TF_run_001.adj"], cwd=collector_dir, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(refused.returncode, 0)
            self.assertFalse(list(collector_dir.glob("TF_run_*.adj")))
