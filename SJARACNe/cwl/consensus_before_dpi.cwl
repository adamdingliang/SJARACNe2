#!/usr/bin/env cwl-runner
cwlVersion: v1.0
class: Workflow
id: main
label: Reconstruct a regulatory network with consensus before DPI
doc: |
  Prepare inputs, accumulate retained resample scores in memory, and retain
  recurrent edges. Average MI over supporting runs and apply DPI once to the
  consensus graph. Finally annotate the pruned network using the full expression
  matrix. Set write_raw_graphs to retain the per-seed graphs for inspection.

  This is the public CLI's consensus-first CWL entry point. The CLI supplies
  resolved scientific_options with consensus_order set to consensus-first;
  direct callers must supply the same order. The shared adapter revalidates
  settings and provenance. CWL schedules jobs and localizes their input files.
  Use dpi_before_consensus.cwl for the historical DPI-first processing order.
requirements:
  InlineJavascriptRequirement: {}
  MultipleInputFeatureRequirement: {}
  ScatterFeatureRequirement: {}
  StepInputExpressionRequirement: {}
inputs:
  exp_file: File
  probe_file: File
  aracne_config_dir: Directory
  scientific_options: Any
  bootstrap_num: int
  mi_backend:
    type: string
    default: cpu
    doc: Native AP-MI scoring backend for each resample, cpu or cuda
  write_raw_graphs:
    type: boolean
    default: false
    doc: Scatter resamples and retain their individual raw graphs.
  consensus_workers:
    type: int
    default: 1
    doc: CPU workers for in-memory consensus. CUDA requires one worker.
  verify_raw_hashes:
    type: boolean
    default: false
    doc: Retain and re-read raw graphs to verify producer SHA-256 hashes before consensus.
  network_qc:
    type: boolean
    default: true
    doc: Set false to skip the final network QC report and metric tables.

# Public output keys and historical filenames are preserved. out_dir is an
# enhanced network file, despite its historical directory-like name.
outputs:
  out_dir: {type: File, outputSource: consensus_and_dpi/enhanced_network}
  consensus_network: {type: File, outputSource: consensus_and_dpi/network}
  bootstrap_info: {type: File, outputSource: consensus_and_dpi/bootstrap_info}
  parameter_info: {type: File, outputSource: consensus_and_dpi/parameter_info}
  parameters: {type: File, outputSource: prepare_inputs/parameters}
  # Export scatter artifacts into the owned engine output directory so default
  # cwltool cleanup does not remove the auditable resample evidence.
  adjacencies: {type: 'File[]', outputSource: resample_and_estimate_mi/adjacency}
  run_provenance:
    type: File[]
    outputSource: [resample_and_estimate_mi/provenance, consensus_and_dpi/collected_provenance]
    linkMerge: merge_flattened
  native_stdout:
    type: File[]
    outputSource: [resample_and_estimate_mi/native_stdout, consensus_and_dpi/collected_stdout]
    linkMerge: merge_flattened
  native_stderr:
    type: File[]
    outputSource: [resample_and_estimate_mi/native_stderr, consensus_and_dpi/collected_stderr]
    linkMerge: merge_flattened
  consensus_provenance: {type: File, outputSource: consensus_and_dpi/provenance}
  consensus_native_stdout: {type: File, outputSource: consensus_and_dpi/native_stdout}
  consensus_native_stderr: {type: File, outputSource: consensus_and_dpi/native_stderr}
  network_qc_html: {type: 'File?', outputSource: report_network_qc/html}
  network_qc_summary: {type: 'File?', outputSource: report_network_qc/summary}
  network_qc_drivers: {type: 'File?', outputSource: report_network_qc/drivers}
steps:
  # Runs once: validate IDs/settings and prepare LF-normalized copies.
  prepare_inputs:
    label: Validate and prepare expression and hub inputs
    run: prepare_inputs.cwl
    in:
      exp_file: exp_file
      probe_file: probe_file
      aracne_config_dir: aracne_config_dir
      scientific_options: scientific_options
      bootstrap_num: bootstrap_num
      mi_backend: mi_backend
      in_memory_consensus: create_resample_seeds/in_memory_consensus
      consensus_workers: consensus_workers
    out: [expression, hubs, parameters, validation_report]
  # An empty seed list skips scatter for the in-memory path. The native
  # collector then processes the same seeds from 1 through bootstrap_num.
  create_resample_seeds:
    label: Select resample storage and optional scatter seeds
    run:
      class: ExpressionTool
      requirements:
        InlineJavascriptRequirement: {}
      inputs:
        bootstrap_num: int
        write_raw_graphs: boolean
        verify_raw_hashes: boolean
      outputs:
        int_array: int[]
        in_memory_consensus: boolean
      expression: |
        ${
          var inMemory = !inputs.write_raw_graphs && !inputs.verify_raw_hashes;
          var seeds = [];
          if (!inMemory) {
            for (var seed = 1; seed <= inputs.bootstrap_num; seed++) {
              seeds.push(seed);
            }
          }
          return {int_array: seeds, in_memory_consensus: inMemory};
        }
    in:
      bootstrap_num: bootstrap_num
      write_raw_graphs: write_raw_graphs
      verify_raw_hashes: verify_raw_hashes
    out: [int_array, in_memory_consensus]
  # One job per seed: sample observations, estimate MI and apply its cutoff.
  # consensus-first uses --raw-mi, so these graphs have not undergone DPI.
  resample_and_estimate_mi:
    label: Resample observations and estimate significant MI edges
    run: resample_and_estimate_mi.cwl
    in:
      exp_file: prepare_inputs/expression
      probe_file: prepare_inputs/hubs
      aracne_config_dir: aracne_config_dir
      settings: prepare_inputs/parameters
      seed: create_resample_seeds/int_array
    scatter: seed
    out: [adjacency, provenance, native_stdout, native_stderr]
  # Fold scores directly, or verify the file-backed scatter before aggregation.
  consensus_and_dpi:
    label: Build the consensus graph and apply DPI
    run: consensus_and_dpi.cwl
    in:
      exp_file: prepare_inputs/expression
      probe_file: prepare_inputs/hubs
      aracne_config_dir: aracne_config_dir
      settings: prepare_inputs/parameters
      adjacencies: resample_and_estimate_mi/adjacency
      run_provenance: resample_and_estimate_mi/provenance
      verify_raw_hashes: verify_raw_hashes
      in_memory_consensus: create_resample_seeds/in_memory_consensus
      consensus_workers: consensus_workers
    out: [enhanced_network, network, bootstrap_info, parameter_info, provenance, native_stdout, native_stderr,
          collected_provenance, collected_stdout, collected_stderr]

  # Run the same graph report on the final consensus for either processing order.
  report_network_qc:
    label: Report network quality control
    run: report_network_qc.cwl
    in:
      enabled: network_qc
      network: consensus_and_dpi/network
      hubs: prepare_inputs/hubs
      expression:
        source: prepare_inputs/expression
        valueFrom: '$(inputs.enabled ? self : null)'
      validation_report: prepare_inputs/validation_report
      network_type:
        source: scientific_options
        valueFrom: $(self.network_type || null)
    out: [html, summary, drivers]
