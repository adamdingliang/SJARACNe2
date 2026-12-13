#ifndef SJARACNE_CONSENSUS_H
#define SJARACNE_CONSENSUS_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "param.h"

class Microarray_Set;
class Matrix;

/**
 * Accumulate one supporting weight per directed edge per seed, in seed order.
 * Native raw-graph ingestion and in-memory CPU and CUDA consensus use this tally.
 * A failed addition may leave partial state. Abandon this accumulator on error.
 */
class ConsensusAccumulator
{
public:
   ConsensusAccumulator(std::size_t geneCount, const std::vector<int>& sources);

   // Consume an unpruned graph in the original expression marker index space.
   // Seed numbering starts at 1. Return the number of supporting edges read.
   std::uint64_t addSeed(const Matrix& matrix, int seed);

   // Build the K-selected graph and release the dense tally before DPI.
   void finish(Microarray_Set& data, Matrix& matrix, Parameter& parameters);

   std::size_t bytes() const { return accumulatorBytes; }

private:
   struct Row
   {
      explicit Row(std::size_t genes) : sums(genes, 0.0), counts(genes, 0) { }
      std::vector<double> sums;
      std::vector<std::uint32_t> counts;
      void release();
   };

   bool addEdge(std::size_t source, int target, double mi);

   const std::size_t geneCount;
   const std::vector<int> sources;
   std::vector<Row> rows;
   std::size_t accumulatorBytes = 0;
   std::size_t completedSeeds = 0;
   bool finished = false;

   friend std::vector<std::string> buildConsensusFromManifest(
      Microarray_Set& data, const std::vector<int>& sources, Matrix& matrix,
      Parameter& parameters);
};

/**
 * Build the directed, K-supported mean-MI graph for the caller's final DPI pass.
 *
 * Each manifest entry must represent one distinct resample. Every raw graph
 * must contain exactly the supplied source rows, in the supplied order,
 * including source-only rows for empty regulons. A graph contributes at most
 * one observation per source-target pair. The mean divides by supporting runs,
 * not all runs; an emitted zero MI still counts as support.
 *
 * Read each complete resample sequentially, with one open raw input and one
 * 1 MiB read buffer. Dense accumulators cost H*G*(sizeof(double)+sizeof(uint32_t))
 * bytes (normally 12*H*G), where H is the requested source count and G is the
 * expression gene count. Rows are released as their retained edges enter Matrix.
 * Expression data, the retained graph, parser buffers and allocator overhead are
 * additional. Enough RAM is required; no disk-cache or repeated-pass fallback is
 * used. Each edge's additions follow manifest order for deterministic means.
 *
 * @param data Expression markers/IDs; matched source markers become active.
 * @param sources Distinct valid marker indices defining the raw row order.
 * @param matrix Receives the selected edges and explicit source-row presence.
 * @param parameters Supplies the manifest/K and receives run/edge counters.
 * @return Resolved raw input paths in manifest order, for later output checks.
 * @throws std::string If an input, row, MI value or protected output is invalid.
 *
 * No DPI or output writing occurs here. On failure, matrix/data/counters may
 * already be partially updated; the caller must abandon that reconstruction.
 */
std::vector<std::string> buildConsensusFromManifest(
   Microarray_Set& data, const std::vector<int>& sources, Matrix& matrix,
   Parameter& parameters);

/**
 * Reject existing output aliases to the supplied network inputs.
 *
 * Device/inode identity covers aliases and hardlinks to the expression file,
 * source/annotation lists, manifest and supplied raw graphs. This read-only
 * preflight does not create/truncate outputs or lock filesystem identities.
 * The caller repeats it after resolving default output names, before writing.
 *
 * @param parameters Configured inputs, network output and optional DPI witness.
 * @param rawInputs Raw graphs to protect; empty for raw-MI inference mode.
 * @throws std::string If an existing output aliases a protected input or the
 *     two outputs refer to the same existing file.
 */
void validateNativeOutputPaths(const Parameter& parameters,
                               const std::vector<std::string>& rawInputs);

#endif
