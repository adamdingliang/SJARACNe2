#!/usr/bin/env cwl-runner
cwlVersion: v1.0
class: CommandLineTool
id: main
label: Build a consensus graph and apply DPI
doc: |
  Accumulate retained scores directly in memory or read the file-backed
  scatter after validating its seed and input/runtime fingerprints. Retain
  edges with at least K supporting runs, average MI over supporting runs, and
  apply DPI to the consensus graph. Annotate only the final pruned network
  using the full expression matrix.
baseCommand: [python3, -m, SJARACNe.bin.wdl_workflow]
requirements:
  InlineJavascriptRequirement:
    expressionLib:
      - |
        function compareSeeds(left, right) {
          return Number(left.basename.match(/[0-9]+/)[0])
                 - Number(right.basename.match(/[0-9]+/)[0]);
        }
  ResourceRequirement:
    coresMin: '$(inputs.in_memory_consensus ? inputs.consensus_workers : 1)'
  InitialWorkDirRequirement:
    listing:
      - entryname: request.json
        entry: |
          ${
            var request = {
              exp_file: inputs.exp_file.path,
              probe_file: inputs.probe_file.path,
              aracne_config_dir: inputs.aracne_config_dir.path,
              settings: inputs.settings.path,
              adjacencies: inputs.adjacencies.map(function(file) { return file.path; }),
              run_provenance: inputs.run_provenance.map(function(file) { return file.path; }),
              verify_raw_hashes: inputs.verify_raw_hashes,
              in_memory_consensus: inputs.in_memory_consensus
            };
            if (inputs.in_memory_consensus) {
              request.consensus_workers = inputs.consensus_workers;
            }
            return JSON.stringify(request);
          }
arguments: [consensus, request.json]

inputs:
  exp_file: File
  probe_file: File
  aracne_config_dir: Directory
  settings: File
  adjacencies: File[]
  run_provenance: File[]
  verify_raw_hashes:
    type: boolean
    default: false
    doc: Verify raw graph SHA-256 hashes; metadata and seed checks always run
  in_memory_consensus:
    type: boolean
    default: false
  consensus_workers:
    type: int
    default: 1
outputs:
  enhanced_network:
    type: File
    outputBinding: {glob: results/consensus_network_ncol_.txt}
  network:
    type: File
    outputBinding: {glob: results/consensus_network_3col_.txt}
  bootstrap_info:
    type: File
    outputBinding: {glob: results/bootstrap_info_.txt}
  parameter_info:
    type: File
    outputBinding: {glob: results/parameter_info_.txt}
  provenance:
    type: File
    outputBinding: {glob: consensus_provenance.json}
  native_stdout:
    type: File
    outputBinding: {glob: consensus.native.stdout.txt}
  native_stderr:
    type: File
    outputBinding: {glob: consensus.native.stderr.txt}
  collected_provenance:
    type: File[]
    outputBinding:
      glob: 'run_*_provenance.json'
      outputEval: $(self.sort(compareSeeds))
  collected_stdout:
    type: File[]
    outputBinding:
      glob: 'native.*.stdout.txt'
      outputEval: $(self.sort(compareSeeds))
  collected_stderr:
    type: File[]
    outputBinding:
      glob: 'native.*.stderr.txt'
      outputEval: $(self.sort(compareSeeds))
