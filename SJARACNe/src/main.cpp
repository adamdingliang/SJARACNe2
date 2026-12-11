//------------------------------------------------------------------------------------
// Copyright (C) 2003  Columbia Genome Center * All Rights Reserved. *
//
// Modifications by S.V. Rice, 2017; this version assumes adaptive_partitioning
//------------------------------------------------------------------------------------

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <fstream>
#include <future>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <sys/stat.h>
#include "apmi.h"
#include "apmi_null_model.h"
#include "consensus.h"
#include "matrix.h"
#ifdef SJARACNE_ENABLE_CUDA
#include "cuda/apmi_cuda.h"
#endif

//------------------------------------------------------------------------------------

const char *option[] =
{
"-a <algorithm>     default: adaptive_partitioning",
"-c <+/-probeId %>  Conditional network reconstruction, default: NONE [****]\n"
"                   [format: \"+24 0.35\", \"-1973_s_at 0.4\"]",
"-e <tolerance>     DPI tolerance, default: 1",
"--dynamic-dpi      Opt in to experimental hub-size-dependent DPI; requires -s,\n"
"                   excludes fixed -e, adjacency replay -j and conditional -c",
"--dpi-href <count> Dynamic DPI reference source rows, positive integer; default: 479",
"--dpi-slope <s>    Dynamic DPI increase per doubling of H above href;\n"
"                   finite positive value, default: 0.05",
"--dpi-max <value>  Dynamic DPI epsilon cap, finite in [0,1); default: 0.30",
"--dpi-offset <e>   Dynamic DPI baseline offset, finite in [0,1); default: 0",
"--raw-mi          Emit above-cutoff MI before DPI, 17 digits and all -s rows",
"--consensus-inputs <file> Ordered raw-MI input paths, one per manifest line",
"--consensus-seed-count <B> Accumulate B resampled MI graphs in memory from seed 1",
"--consensus-batch-size <N> Log completed batch boundaries every N seeds; default: 10",
"--consensus-workers <W> Parallel CPU resamples for in-memory consensus; default: 1",
"--min-recurrence <K> Inclusive support required by native consensus; default: 20",
"-f <mean> <cv>     Gene filter by the mean and coefficient of variance (cv) of\n"
"                   the expression values, default: mean=0, cv=0",
"-H <ARACNE_HOME>   Directory containing ARACNE configuration files,\n"
"                   default: current working directory",
"-h <probeId>       Hub gene (only MI w/ hub gene will be computed),\n"
"                   default: NONE",
"--h | --help       Display this help and exit",
"-i <file>          Input gene expression profile dataset (required)",
"-j <file>          Existing adjacency matrix (.adj) file",
"-k <kernel_width>  Gaussian kernel width (accurate method only),\n"
"                   default: determined by program",
"-l <file>          File containing a list of probes annotated as transcription\n"
"                   factors in the input dataset, default: NONE [***]",
"-M pchip           Opt in to the bundled experimental AP-MI PCHIP cutoff;\n"
"                   requires -N 40, m=50..10000 and p=1e-7..0.05; no tail flag",
"--mi-backend <cpu|cuda> AP-MI backend, default: cpu; cuda requires the optional build",
"--cuda-check       Report the CUDA device for the optional build and exit",
"--cuda-seed-count <count> Estimate consecutive CUDA raw-MI seeds starting at -S;\n"
"                   write TF_run_<seed>.adj files in the working directory",
"--cuda-consensus-batch-size <count> Compatibility option for in-memory CUDA\n"
"                   consensus with '--cuda-seed-count'.",
"-N <npar_limit>    Maximum allowed value of npar, default: 20",
"-S <Seed>	    Initial seed for random number generator, default: 1",
"-n <level>         Array measurement noise level, default: 0",
"-o <file>          Output file name (optional) [*]",
"-p <p-value>       P-value for MI threshold (e.g., 1e-7), default: 1 [**]",
"-r <sample_number> Legacy full-size bootstrap with replacement; retained only\n"
"                   for reproducibility, default: 0 (disabled)",
"-s <file>          File containing a list of probes for which a subnetwork will\n"
"                   be constructed, default: NONE",
"-t <threshold>     MI threshold, default: 0",
"-u <count|percent> Fixed-size subsampling without replacement, e.g. 80 or 80%;\n"
"                   default: disabled in the native command",
"-v <verbose>       on|off, default: off",
"-W <file>          Benchmark diagnostic: per-source counts of pre-DPI edges\n"
"                   with at least 1, 2, 3, 5, or 10 qualifying witnesses"
};

const int NUM_USAGE_NOTES = 4;

const char *usageNotes[NUM_USAGE_NOTES] =
{
"   [*] If no output file is specified by the user, an output will be\n"
"       automatically generated in the same directory as the input file by\n"
"       appending some of the parameter values, such as kernel width, MI\n"
"       threshold, tolerance and so on, at the end of the input file name, and\n"
"       changing the file extension to \".adj\".",
"  [**] If the '-t' option is supplied, it will enforce the program to use the\n"
"       specified MI threshold, therefore the '-p' option will be ignored.\n"
"       Otherwise, the program will automatically determine the MI threshold\n"
"       given the p-value. The default, p-value=1, will preserve all pairwise MI.",
" [***] This option is ideal for transcriptional network reconstruction. If\n"
"       provided, DPI will not remove any connection of a transcription factor (TF)\n"
"       by connections between two probes not annotated as TFs. This option is\n"
"       often used in conjunction with '-s', which specifies a list of probes that\n"
"       are either the same or a subset of the probes specified by '-l'.",
"[****] Conditional network reconstructs the network given a specified probe being\n"
"       most expressed or least expressed. In the format that follows '-c', probeId\n"
"       indicates the probe to be conditioned on; '+' or '-' specify whether the\n"
"       upper or lower tail of the probe's expression should be used as the\n"
"       condition, and '%' is a percentage between (0,1) specifying the proportion\n"
"       of samples used as the conditioning subset. Example usage: \"-c +24 0.35\",\n"
"       \"-c -1973_s_at 0.4\"."
};

//------------------------------------------------------------------------------------
// writeUsage() writes usage to stdout

void writeUsage(const char *progname)
{
   std::printf("Usage: %s [OPTION] ...\n\n", progname);

   for (const char *line : option)
      std::printf("    %s\n", line);

   std::printf("\n");

   for (int i = 0; i < NUM_USAGE_NOTES; i++)
      std::printf("%s\n", usageNotes[i]);
}

//------------------------------------------------------------------------------------

double parseFiniteNumericOption(const char *optionName, const char *argument)
{
   const std::string text = argument == NULL ? "" : argument;
   if (text.empty())
      throw std::string("Option '") + optionName + "' requires a finite numeric value.";

   errno = 0;
   char *end = NULL;
   const double value = std::strtod(text.c_str(), &end);
   if (errno == ERANGE || end == text.c_str() || *end != '\0' || !std::isfinite(value))
      throw std::string("Option '") + optionName + "' requires a finite numeric value, not '" +
            text + "'.";
   return value;
}

//------------------------------------------------------------------------------------

int parseDynamicDpiReference(const std::string& argument)
{
   if (argument.empty())
      throw std::string("Option '--dpi-href' requires a positive integer.");
   for (std::string::const_iterator c = argument.begin(); c != argument.end(); ++c)
      if (*c < '0' || *c > '9')
         throw std::string("Option '--dpi-href' requires a positive integer, not '") + argument + "'.";
   errno = 0;
   char *end = NULL;
   const long value = std::strtol(argument.c_str(), &end, 10);
   if (errno == ERANGE || *end != '\0' || value < 1 || value > INT_MAX)
      throw std::string("Option '--dpi-href' must be an integer in [1,2147483647].");
   return static_cast<int>(value);
}

//------------------------------------------------------------------------------------

/**
 * Parse a positive integer from decimal digits.
 * Signs, fractions and partially parsed values are rejected before conversion;
 * the supported run-count range is also bounded by INT_MAX in the manifest.
 *
 * @param optionName Name of the option receiving the value.
 * @param text Literal value supplied to the option.
 * @return An integer in [1, INT_MAX].
 * @throws std::string If the token is not a supported positive integer.
 */
int parsePositiveInteger(const char *optionName, const std::string& text)
{
   const std::string option = std::string("Option '") + optionName + "'";
   if (text.empty())
      throw option + " requires a positive integer.";
   for (std::string::const_iterator c = text.begin(); c != text.end(); ++c)
      if (*c < '0' || *c > '9')
         throw option + " requires a positive integer.";
   errno = 0;
   char *end = NULL;
   const long value = std::strtol(text.c_str(), &end, 10);
   if (errno == ERANGE || *end != '\0' || value < 1 || value > INT_MAX)
      throw option + " must be in [1,2147483647].";
   return static_cast<int>(value);
}

Parameter parseParameter(int argc, char *argv[])
{
   Parameter p; // initializes parameters to default values

   std::string temp;
   const char *seedArgument = NULL;
   int legacyCudaConsensusBatchSize = 0;

   int nextArgument = 1;
   while (nextArgument < argc && argv[nextArgument][0] == '-' &&
          argv[nextArgument][1] != '\0')
   {
      const char *optionToken = argv[nextArgument++];
      if (optionToken[1] == '-' && optionToken[2] == '\0')
         break;

      const char *attachedValue = optionToken + 2;
      const auto takeValue = [&]() -> const char *
      {
         if (*attachedValue != '\0')
         {
            const char *value = attachedValue;
            attachedValue = "";
            return value;
         }

         // Detached values may begin with a dash, including a literal "--".
         return nextArgument < argc ? argv[nextArgument++] : "";
      };

      switch (optionToken[1])
      {
         case 'a': temp         = takeValue(); break;            // algorithm
         case 'c': temp         = takeValue();                   // condition
                   p.condition  = temp.substr(0,1);
                   p.controlId  = temp.substr(1);
                   p.percent    = std::atof(takeValue());
               break;
         case 'e': p.eps        = parseFiniteNumericOption("-e", takeValue()); // DPI tolerance
                   p.epsSpecified = true;
                   break;
         case '-':
         {
            const std::string longArgument = attachedValue;
            attachedValue = "";
            const std::size_t equal = longArgument.find('=');
            const std::string name = longArgument.substr(0, equal);
            const bool inlineValue = equal != std::string::npos;
            // These modes share the executable but have different inputs:
            // --raw-mi emits one above-cutoff, unpruned graph; --consensus-inputs
            // combines previously thresholded graphs. checkParameter enforces the
            // mutually exclusive settings before expression data are read.
            if (name == "raw-mi")
            {
               if (inlineValue)
                  throw std::string("Option '--raw-mi' is a flag and takes no value.");
               // The flag selects canonical/full-precision output; it does not
               // silently override an explicit DPI request. Validation requires
               // epsilon=1 and rejects dynamic DPI for raw resample output.
               p.rawMi = true;
            }
            else if (name == "mi-backend")
            {
               const std::string value = inlineValue ? longArgument.substr(equal + 1) : takeValue();
               if (value != "cpu" && value != "cuda")
                  throw std::string("Option '--mi-backend' requires 'cpu' or 'cuda'.");
               p.cudaMi = value == "cuda";
            }
            else if (name == "cuda-seed-count")
            {
               const std::string value = inlineValue ? longArgument.substr(equal + 1) : takeValue();
               p.cudaSeedCount = parsePositiveInteger("--cuda-seed-count", value);
            }
            else if (name == "cuda-consensus-batch-size")
            {
               const std::string value = inlineValue ? longArgument.substr(equal + 1) : takeValue();
               legacyCudaConsensusBatchSize = parsePositiveInteger("--cuda-consensus-batch-size", value);
            }
            else if (name == "consensus-seed-count" || name == "consensus-batch-size" ||
                     name == "consensus-workers")
            {
               const std::string value = inlineValue ? longArgument.substr(equal + 1) : takeValue();
               const int number = parsePositiveInteger(("--" + name).c_str(), value);
               if (name == "consensus-seed-count")
                  p.consensusSeedCount = number;
               else if (name == "consensus-batch-size")
                  p.consensusBatchSize = number;
               else
                  p.consensusWorkers = number;
            }
            else if (name == "consensus-inputs")
            {
               p.consensusInputs = inlineValue ? longArgument.substr(equal + 1) : takeValue();
               if (p.consensusInputs.empty())
                  throw std::string("Option '--consensus-inputs' requires a manifest path.");
            }
            else if (name == "min-recurrence")
            {
               const std::string value = inlineValue ? longArgument.substr(equal + 1) : takeValue();
               p.minRecurrence = parsePositiveInteger("--min-recurrence", value);
               p.minRecurrenceSpecified = true;
            }
            else if (name == "dynamic-dpi")
            {
               if (inlineValue)
                  throw std::string("Option '--dynamic-dpi' is a flag and takes no value.");
               p.dynamicDpi = true;
            }
            else if (name == "dpi-href" || name == "dpi-slope" || name == "dpi-max" || name == "dpi-offset")
            {
               const std::string value = inlineValue ? longArgument.substr(equal + 1) : takeValue();
               p.dynamicDpiParametersSpecified = true;
               if (name == "dpi-href")
                  p.dpiHref = parseDynamicDpiReference(value);
               else if (name == "dpi-slope")
                  p.dpiSlope = parseFiniteNumericOption("--dpi-slope", value.c_str());
               else if (name == "dpi-max")
                  p.dpiMax = parseFiniteNumericOption("--dpi-max", value.c_str());
               else
                  p.dpiOffset = parseFiniteNumericOption("--dpi-offset", value.c_str());
            }
            else
               throw std::string("unknown parameter --") + longArgument;
            break;
         }
         case 'f': p.mean       = std::atof(takeValue());        // mean
                   p.cv         = std::atof(takeValue());        // coefficient of variance
                   break;
         case 'H': p.home_dir   = takeValue(); break;            // ARACNE_HOME
         case 'h': p.hub        = takeValue(); break;            // hub gene
         case 'i': p.infile     = takeValue(); break;            // input file
         case 'j': p.adjfile    = takeValue(); break;            // adjacency matrix file
         case 'k': p.sigma      = std::atof(takeValue()); break; // gaussian kernel width
         case 'l': p.annotfile  = takeValue(); break;            // TF annotation file
         case 'M': p.nullModelFile = takeValue();                 // AP-MI null model
                   if (p.nullModelFile == "")
                      throw std::string("Option '-M' requires the bundled model name 'pchip'.");
                   break;
         case 'N': p.nparLimit  = std::atoi(takeValue()); break; // max npar value
         case 'S': seedArgument = takeValue(); break;            // seed
         case 'n': p.correction = std::atof(takeValue()); break; // correction for noise
         case 'o': p.outfile    = takeValue(); break;            // output file
         case 'p': p.pvalue     = parseFiniteNumericOption("-p", takeValue()); break; // p-value
         case 'r': p.sample     = std::atoi(takeValue()); break; // bootstrap sample number
         case 's': p.subnetfile = takeValue();                   // subset of probes
                   if (p.subnetfile == "")
                      throw std::string("Option '-s' requires a subnetwork file.");
                   break;
         case 't': p.threshold  = parseFiniteNumericOption("-t", takeValue()); // mi threshold
                   p.thresholdSpecified = true;
                   break;
         case 'u': p.subsampleSpec = takeValue();                // unique subsample
                   if (p.subsampleSpec == "")
                      throw std::string("Option '-u' requires an exact count or "
                                        "percentage such as 80%.");
                   break;
         case 'v': p.verbose    = takeValue(); break;            // verbose
         case 'W': p.dpiWitnessFile = takeValue();               // DPI witness diagnostic
                   if (p.dpiWitnessFile == "")
                      throw std::string("Option '-W' requires an output file.");
                   break;
         default : throw std::string("unknown parameter ") + optionToken;
      }
   }

   if (p.dynamicDpi && nextArgument < argc)
      throw std::string("Unexpected positional argument '") + argv[nextArgument] +
            "' with '--dynamic-dpi'; this flag takes no value.";

   // The legacy parser stops at a positional token or '--'. Do not let a
   // new experimental option silently disappear in that unconsumed tail.
   // Inspect only remaining arguments: an already-consumed filename may
   // legitimately equal one of these option names.
   for (int argument = nextArgument; argument < argc; ++argument)
   {
      const std::string remaining = argv[argument];
      const std::string name = remaining.substr(0, remaining.find('='));
      if (name == "--mi-backend")
         throw std::string("Option '--mi-backend' cannot follow positional arguments or '--'.");
      if (name == "--cuda-seed-count" || name == "--cuda-consensus-batch-size" ||
          name == "--consensus-seed-count" || name == "--consensus-batch-size" ||
          name == "--consensus-workers")
         throw std::string("Option '") + name + "' cannot follow positional arguments or '--'.";
      if (name == "--dynamic-dpi" || name == "--dpi-href" ||
          name == "--dpi-slope" || name == "--dpi-max" || name == "--dpi-offset" ||
          name == "--raw-mi" || name == "--consensus-inputs" || name == "--min-recurrence")
         throw std::string("Dynamic DPI option '") + name +
               "' was not parsed; these options cannot follow positional arguments or '--'.";
   }

   if (legacyCudaConsensusBatchSize != 0)
   {
      if (!p.cudaMi || p.cudaSeedCount == 0 || p.consensusSeedCount != 0 || p.consensusBatchSize != 0)
         throw std::string("Option '--cuda-consensus-batch-size' requires '--mi-backend cuda' and "
                           "'--cuda-seed-count'; omit '--consensus-seed-count' and '--consensus-batch-size'.");
      p.consensusSeedCount = p.cudaSeedCount;
      p.consensusBatchSize = legacyCudaConsensusBatchSize;
      p.cudaSeedCount = 0;
   }

   if (seedArgument != NULL)
      p.seed = p.cudaSeedCount == 0 && p.consensusSeedCount == 0
         ? std::atoi(seedArgument) : parsePositiveInteger("-S", seedArgument);
   checkParameter(p);

   if (p.cudaSeedCount != 0)
   {
      if (!p.cudaMi || !p.rawMi)
         throw std::string("Option '--cuda-seed-count' requires '--mi-backend cuda' and '--raw-mi'.");
      if (p.cudaSeedCount - 1 > INT_MAX - p.seed)
         throw std::string("The CUDA batch extends beyond the maximum seed 2147483647.");
   }

   std::cout << "Displaying parameters" << std::endl;
   displayParameter(p);

   return p;
}

//------------------------------------------------------------------------------------

void findLegacyThreshold(int n, Parameter& p)
{
   std::string filename = p.home_dir + "config_threshold.txt";

   std::ifstream infile(filename.c_str());
   if (!infile.is_open())
      throw "Unable to open " + filename;

   std::string line;

   std::getline(infile, line);
   while (line.length() > 0 && line[0] == '>')
      std::getline(infile, line);

   std::istringstream sin(line);

   if (!sin.good() || sin.peek() == EOF)
      throw "Configuration file format error: " + filename;

   double alpha, beta, gamma;
   sin >> alpha >> beta >> gamma;
   p.threshold = (alpha - std::log(p.pvalue)) / (-beta - gamma * n);

   infile.close();
}

//------------------------------------------------------------------------------------

void findEstimatorMatchedThreshold(int n, Parameter& p, std::ostream& log)
{
   if (std::string(adaptivePartitionKernelSchema()) != "sjaracne-apmi-v1")
      throw std::string("Bundled PCHIP data do not match the active AP-MI kernel schema.");
   p.threshold = Apmi::pchipCutoff(n, p.pvalue, p.nparLimit);
   p.thresholdMethod = "experimental PCHIP empirical cutoff";
   p.pchipPrimarySha256 = Apmi::pchipPrimarySha256();
   p.pchipDataSha256 = Apmi::pchipDataSha256();
   p.pchipSummarySha256 = Apmi::pchipSummarySha256();
   p.pchipActualM = n;
   log << "[THRESHOLD] WARNING: PCHIP is experimental; uniform +/-10% "
          "null-rate accuracy and biological FDR are not established." << std::endl;
   if (n % 50 != 0)
      log << "[THRESHOLD] WARNING: m=" << n
          << " is off the tested 50-step grid; this is unvalidated interpolation."
          << std::endl;
   if (p.pvalue < 0.0005)
      log << "[THRESHOLD] WARNING: p is outside the principal assessment range "
             "[0.0005,0.05]; this boundary is not a demonstrated failure threshold."
          << std::endl;
   if (p.pvalue <= 1e-5)
      log << "[THRESHOLD] WARNING: extreme-tail Monte Carlo precision is limited; "
             "10M validation draws expect only 100, 10 and 1 exceedances at "
             "p=1e-5,1e-6,1e-7. Interpolation does not guarantee 10% accuracy."
          << std::endl;
}

//------------------------------------------------------------------------------------

void readExpressionData(const Parameter& p, Microarray_Set& data)
{
   data.read(p.infile);

   if (p.mean > 0.0 || p.cv > 0.0)
      std::cout << data.filter(p.mean, p.cv)
                << " markers disabled due to lack of dynamic range."
                << std::endl << std::endl;
}

void requireNewBatchOutput(const std::string& path, bool cuda)
{
   struct stat status;
#ifdef _WIN32
   const int result = stat(path.c_str(), &status);
#else
   const int result = lstat(path.c_str(), &status);
#endif
   if (result == 0)
      throw std::string(cuda ? "Refusing to replace existing CUDA batch output: "
                             : "Refusing to replace existing in-memory consensus output: ") + path;
}

std::vector<int> resolveNetworkSources(const Parameter& p, const Microarray_Set& data,
                                       std::ostream& log = std::cout)
{
   std::vector<int> ids;

   if (p.hub != "")
   {
      std::string hub = p.hub;

      if (hub.length() == 0 || hub[0] != '_')
         hub = "_" + hub;

      int hubId = data.getProbeId(hub);
      if (hubId == -1)
         throw "Cannot find the hub probe: " + p.hub + ", nothing to be computed!";

      ids.push_back(hubId);
   }

   int numSubnets = p.subnet.size();
   int numMissingSubnets = 0;

   for (int i = 0; i < numSubnets; i++)
   {
      int gid = data.getProbeId(p.subnet[i]);
      if (gid == -1)
      {
         log << "Cannot find probe: " << p.subnet[i] << " in \""
             << p.subnetfile << "\" ... ignored." << std::endl;
         numMissingSubnets++;
      }
      else
         ids.push_back(gid);
   }

   if (p.subnetfile != "")
   {
      log << "[SUBNETWORK] Requested: " << numSubnets
          << ", matched: " << ids.size()
          << ", missing: " << numMissingSubnets << std::endl;

      if (ids.size() == 0)
      {
         std::ostringstream s;
         s << "Subnetwork file \"" << p.subnetfile << "\" was supplied, but zero "
           << "probe IDs matched the first column of \"" << p.infile
           << "\" (requested: " << numSubnets
           << "). Refusing to construct an all-gene network.";
         throw s.str();
      }
   }
   return ids;
}

Transfac resolveNetworkTFs(const Parameter& p, const Microarray_Set& data)
{
   Transfac transfac;

   int numTFs = p.tf_list.size();

   for (int i = 0; i < numTFs; i++)
   {
      int gid = data.getProbeId(p.tf_list[i]);
      if (gid == -1)
         std::cout << "Cannot find probe: " << p.tf_list[i] << " in \""
                   << p.annotfile << "\" ... ignored." << std::endl;
      else
         transfac[gid] = 1;
   }
   return transfac;
}

void finishNetwork(Parameter& p, const Microarray_Set& data, const std::vector<int>& ids,
                   Transfac& transfac, Matrix& matrix,
                   const std::vector<std::string>& consensusRawInputs)
{
   if (p.writesConsensus())
      std::cout << "[CONSENSUS] runs=" << p.consensusRuns
                << " K=" << p.minRecurrence << " union_edges=" << p.consensusUnionEdges
                << " candidate_edges=" << p.consensusCandidateEdges
                << " source_rows=" << matrix.sourceRowCount() << std::endl;

   bool dpiApplied = false;

   // Resolve one tolerance for the graph that will actually be pruned. In
   // consensus mode H includes every supplied, matched source row even when K
   // selection leaves it empty; retained edge count is not a substitute for H.
   if (p.dynamicDpi)
   {
      p.dpiActualH = matrix.sourceRowCount();
      if (p.dpiActualH < 2)
         throw std::string("Experimental dynamic DPI requires at least two reconstructed "
                           "source rows; unresolved IDs do not count, but empty rows do.");
      p.eps = resolveDynamicDpiEpsilon(p.dpiActualH, p.dpiHref, p.dpiSlope, p.dpiMax, p.dpiOffset);
      const std::streamsize savedPrecision = std::cout.precision();
      const std::ios::fmtflags savedFlags = std::cout.flags();
      std::cout << "[DPI] WARNING: dynamic epsilon is an experimental engineering policy; "
                   "biological accuracy and a universal anchor or slope are not established."
                << std::endl;
      std::cout << "[DPI] mode=experimental-dynamic H=" << p.dpiActualH
                << " H_ref=" << p.dpiHref
                << " slope=" << std::setprecision(17) << p.dpiSlope
                << " offset=" << p.dpiOffset
                << " epsilon_max=" << p.dpiMax
                << " epsilon=" << p.eps
                << " epsilon_hex=" << std::hexfloat << p.eps << std::endl;
      std::cout.flags(savedFlags);
      std::cout.precision(savedPrecision);
   }

   // Both inferred and consensus candidates use the same DPI implementation.
   // Raw-MI mode has already been validated to keep eps=1, so its resample
   // graphs skip this entire pruning stage and remain inputs for consensus.
   if (p.eps != 1.0)
   {
      if (matrix.hasEnoughSourceRowsForDpi())
      {
         std::cout << "[NETWORK] Applying DPI ..." << std::endl;
         matrix.reduce(p.eps, ids, transfac);
         dpiApplied = true;
      }
      else
         std::cout << "[NETWORK] Skipping DPI: fewer than two source rows are "
                      "available; no eligible triangle can be formed."
                   << std::endl;
   }

   if (p.outfile == "")
      createOutfileName(p);

   // The concrete network filename and all raw inputs are now known. Recheck
   // them immediately before either diagnostic or network output is written.
   if (p.rawMi || p.writesConsensus())
      validateNativeOutputPaths(p, consensusRawInputs);
   if (p.cudaSeedCount != 0 || p.consensusSeedCount != 0)
      requireNewBatchOutput(p.outfile, p.cudaMi);

   if (!p.dpiWitnessFile.empty())
   {
      if (!dpiApplied)
         throw std::string("DPI witness diagnostic '-W' requires DPI to be "
                           "applied, but this network has fewer than two source "
                           "rows.");

      matrix.writeDpiWitnessDiagnostics(p, ids, transfac);
   }

   const DpiEdgeStatistics dpiStatistics = matrix.dpiEdgeStatistics(ids);
   // The writer selects canonical rows/17-digit MI and checked publication
   // for raw/consensus modes; historical inference keeps its output format.
   matrix.write(data, ids, p);

   std::cout << "[DPI_STATS] pre_edges=" << dpiStatistics.preEdges
             << " pruned_edges=" << dpiStatistics.prunedEdges
             << " post_edges=" << dpiStatistics.postEdges
             << " dpi_applied=" << (dpiApplied ? 1 : 0) << std::endl;
}

void reconstructSeed(Parameter& p, Microarray_Set& data,
                     std::unique_ptr<apmi_cuda::CudaResampleScorer> *cudaCache = NULL,
                     Matrix *unpruned = NULL, std::ostream& log = std::cout,
                     std::mutex *randomMutex = NULL)
{
   std::vector<int> lower, upper, selected, *arrays = NULL;

   int controlId = -1;
   int nsample   = data.uarrays.size();

   if (p.controlId != "")
   {
      controlId = data.getProbeId(p.controlId);
      if (controlId == -1)
         throw "Cannot find marker: " + p.controlId;

      data.getHighLowPercent(p.percent, controlId, lower, upper);
      arrays = (p.condition == "+" ? &upper : &lower);
      nsample = arrays->size();
   }

   if (p.subsampleSpec != "")
   {
      p.samplingPopulation = nsample;
      p.samplingSize = resolveSubsampleSize(p.subsampleSpec, nsample);
      p.samplingMethod = "fixed-size without replacement";

      data.sampleWithoutReplacement(selected, p.samplingSize,
                                    static_cast<unsigned int>(p.seed), arrays);
      arrays = &selected;
      nsample = selected.size();

      log << "[SAMPLING] Fixed-size sampling without replacement: selected "
          << nsample << " of " << p.samplingPopulation
          << " eligible observations (request: " << p.subsampleSpec
          << ")." << std::endl;

      if (equalIgnoreCase(p.verbose, "on"))
      {
         log << "[SAMPLING] Selected original observation indices (0-based):";
         for (std::vector<int>::const_iterator id = selected.begin();
              id != selected.end(); ++id)
            log << " " << *id;
         log << std::endl;
      }
   }

   if (nsample < 2)
   {
      std::ostringstream s;
      s << "At least 2 observations are required for MI calculation; found "
        << nsample;

      if (arrays != NULL)
         s << " after conditional selection";

      s << ".";
      throw s.str();
   }

   log << "Marker No: " << data.markerset.size()
       << " (" << data.Get_Num_Active_Markers() << " active)"
       << ", Array No: " << nsample << std::endl;

   // Consensus replay is validated to use neutral p=1/t=0 settings and no
   // null model. It therefore reuses saved MI weights without calibrating a
   // new cutoff; ordinary inference still resolves its resample-specific MI
   // threshold here before computing any edges.
   if (p.thresholdSpecified)
   {
      p.thresholdMethod = "explicit -t";
      if (!p.nullModelFile.empty())
         log << "[THRESHOLD] '-M' is ignored because an explicit '-t' "
                "threshold was supplied." << std::endl;
   }
   else if (p.pvalue != 1.0)
   {
      if (!p.nullModelFile.empty())
         findEstimatorMatchedThreshold(nsample, p, log);
      else
      {
         log << "[THRESHOLD] WARNING: no estimator-matched model was "
                "supplied with '-M'; using the legacy affine threshold "
                "calibration for backward compatibility." << std::endl;
         findLegacyThreshold(nsample, p);
         p.thresholdMethod = "legacy affine calibration";
      }

      log << "MI threshold determined for p=" << p.pvalue << ": " << p.threshold
          << std::endl;
      if (!p.pchipPrimarySha256.empty())
         log << "[THRESHOLD] PCHIP cutoff binary64=" << std::setprecision(17)
             << p.threshold << std::setprecision(6) << std::endl;
   }
   else if (!p.nullModelFile.empty())
      log << "[THRESHOLD] '-M' was supplied but p=1 preserves all MI values; "
             "the model is not loaded." << std::endl;

   const std::vector<int> ids = resolveNetworkSources(p, data, log);

   if (p.correction != 0.0)
      data.computeMarkerVariance(arrays);

   // Adaptive-partitioning MI does not consume Marker::bandwidth.  Avoid the
   // unnecessary variance pass and per-marker sort performed by that calculation.

   Transfac transfac = unpruned == NULL ? resolveNetworkTFs(p, data) : Transfac();

   Matrix ordinaryMatrix;
   Matrix& matrix = unpruned == NULL ? ordinaryMatrix : *unpruned;
   // Keep the resolved raw paths for output-alias checks after aggregation.
   std::vector<std::string> consensusRawInputs;

   // Build K-selected, supporting-run mean-MI edges directly in Matrix.
   // This branch bypasses resampling, noise injection and MI estimation below;
   // the existing DPI stage consumes the in-memory candidates afterward.
   if (!p.consensusInputs.empty())
   {
      consensusRawInputs = buildConsensusFromManifest(data, ids, matrix, p);
   }
   else if (p.adjfile != "")
   {
      matrix.read(data, p);
      std::vector<int> missingAdjacencyRows;

      for (std::vector<int>::const_iterator id = ids.begin(); id != ids.end(); ++id)
         if (!matrix.hasAdjacencyRow(*id))
            missingAdjacencyRows.push_back(*id);

      if (!missingAdjacencyRows.empty())
      {
         std::ostringstream s;
         s << "Adjacency file \"" << p.adjfile
           << "\" does not contain a source row for requested hub";

         if (missingAdjacencyRows.size() > 1)
            s << "s";

         s << ": ";

         for (std::vector<int>::size_type i = 0;
              i < missingAdjacencyRows.size(); ++i)
         {
            if (i > 0)
               s << ", ";

            const Marker& marker = data.markerset[missingAdjacencyRows[i]];
            s << marker.accnum.substr(1);
         }

         s << ". Refusing to treat absent adjacency rows as empty networks.";
         throw s.str();
      }
   }
   else
   {
      std::vector<int> bs;

      {
         // Keep legacy rand() sampling and tie-breaking draws together for
         // each parallel seed. Rank construction and MI need no shared RNG.
         std::unique_lock<std::mutex> lock;
         if (randomMutex != NULL)
         {
            lock = std::unique_lock<std::mutex>(*randomMutex);
            std::srand(p.seed);
         }

         if (p.sample > 0)
         {
            p.samplingPopulation = nsample;
            p.samplingSize = nsample;
            p.samplingMethod = "legacy bootstrap with replacement";
            log << "[SAMPLING] WARNING: '-r' uses the deprecated legacy "
                   "full-size bootstrap with replacement. Use '-u' for "
                   "fixed-size sampling without replacement." << std::endl;
            data.bootStrap(bs, arrays);
            arrays = &bs;
         }

         data.addNoise();
      }

      data.createEdgeMatrix(nsample, matrix, p.threshold, controlId, p.correction,
                            p.nparLimit, ids, arrays, p.cudaMi, cudaCache, log);
   }

   if (unpruned == NULL)
      finishNetwork(p, data, ids, transfac, matrix, consensusRawInputs);
}

//------------------------------------------------------------------------------------

#ifdef SJARACNE_ENABLE_CUDA
std::string cudaBatchOutputName(int seed)
{
   std::ostringstream filename;
   filename << "TF_run_" << std::setfill('0') << std::setw(3) << seed << ".adj";
   return filename.str();
}

void runCudaSeedBatch(const Parameter& batch, const std::string& device)
{
   if (!batch.outfile.empty() && batch.outfile != cudaBatchOutputName(batch.seed))
      throw std::string("CUDA batch '-o' must match the first output filename: ") +
            cudaBatchOutputName(batch.seed);

   Parameter output = batch;
   for (int offset = 0; offset < batch.cudaSeedCount; ++offset)
   {
      output.outfile = cudaBatchOutputName(batch.seed + offset);
      requireNewBatchOutput(output.outfile, true);
      validateNativeOutputPaths(output, {});
   }

   Microarray_Set pristine;
   readExpressionData(batch, pristine);
   Microarray_Set data;
   std::unique_ptr<apmi_cuda::CudaResampleScorer> cuda;
   for (int offset = 0; offset < batch.cudaSeedCount; ++offset)
   {
      Parameter p = batch;
      p.seed += offset;
      p.outfile = cudaBatchOutputName(p.seed);
      std::cout << "[BATCH] seed=" << p.seed << std::endl;
      std::cout << "[MI] CUDA device: " << device << std::endl;

      // Restore the exact starting values and RNG for each seed.
      data = pristine;
      std::srand(p.seed);
      reconstructSeed(p, data, &cuda);
   }
}
#endif

void foldConsensusSeed(ConsensusAccumulator& collector, const Parameter& batch,
                       const Matrix& matrix, int seed)
{
   const std::uint64_t edges = collector.addSeed(matrix, seed);
   std::cout << "[COLLECTOR] seed=" << seed << " edges=" << edges << std::endl;
   if (seed % batch.consensusBatchSize == 0 || seed == batch.consensusSeedCount)
      std::cout << "[COLLECTOR] checkpoint=" << seed << std::endl;
}

void runSerialConsensusSeeds(const Parameter& batch, const Microarray_Set& pristine,
                             const std::string& device, ConsensusAccumulator& collector)
{
   Microarray_Set data;
   std::unique_ptr<apmi_cuda::CudaResampleScorer> *cache = NULL;
#ifdef SJARACNE_ENABLE_CUDA
   std::unique_ptr<apmi_cuda::CudaResampleScorer> cuda;
   if (batch.cudaMi)
      cache = &cuda;
#endif
   for (int offset = 0; offset < batch.consensusSeedCount; ++offset)
   {
      Parameter p = batch;
      p.seed = offset + 1;
      std::cout << "[BATCH] seed=" << p.seed << std::endl;
      if (p.cudaMi)
         std::cout << "[MI] CUDA device: " << device << std::endl;
      data = pristine;
      std::srand(p.seed);
      Matrix matrix;
      reconstructSeed(p, data, cache, &matrix);
      foldConsensusSeed(collector, batch, matrix, p.seed);
   }
}

struct ReconstructedSeed
{
   Matrix matrix;
   std::string log;
};

void runParallelConsensusSeeds(const Parameter& batch, const Microarray_Set& pristine,
                               ConsensusAccumulator& collector)
{
   std::mutex randomMutex;
   std::deque<std::future<ReconstructedSeed>> pending;
   int launched = 0;
   for (int offset = 0; offset < batch.consensusSeedCount; ++offset)
   {
      // Bound the number of rank caches and completed matrices in memory.
      // The front future always belongs to the next seed in fold order.
      while (launched < batch.consensusSeedCount &&
             pending.size() < static_cast<std::size_t>(batch.consensusWorkers))
      {
         const int seed = ++launched;
         pending.emplace_back(std::async(std::launch::async, [&batch, &pristine, &randomMutex, seed]()
         {
            Parameter p = batch;
            p.seed = seed;
            Microarray_Set data = pristine;
            ReconstructedSeed result;
            std::ostringstream log;
            reconstructSeed(p, data, NULL, &result.matrix, log, &randomMutex);
            result.log = log.str();
            return result;
         }));
      }

      const int seed = offset + 1;
      try
      {
         ReconstructedSeed result = pending.front().get();
         pending.pop_front();
         std::cout << "[BATCH] seed=" << seed << '\n' << result.log;
         foldConsensusSeed(collector, batch, result.matrix, seed);
      }
      catch (...)
      {
         std::cerr << "In-memory consensus failed at seed " << seed << '.' << std::endl;
         throw;
      }
   }
}

void runInMemoryConsensus(const Parameter& batch, const std::string& device)
{
   Parameter final = batch;
   if (final.outfile.empty())
      final.outfile = "consensus.adj";
   requireNewBatchOutput(final.outfile, batch.cudaMi);
   validateNativeOutputPaths(final, {});

   Microarray_Set pristine;
   readExpressionData(batch, pristine);
   const std::vector<int> sources = resolveNetworkSources(batch, pristine);
   ConsensusAccumulator collector(pristine.markerset.size(), sources);
   std::cout << "[COLLECTOR] accumulator_bytes=" << collector.bytes() << std::endl;
   if (batch.consensusWorkers > 1 && batch.consensusSeedCount > 1)
      runParallelConsensusSeeds(batch, pristine, collector);
   else
      runSerialConsensusSeeds(batch, pristine, device, collector);

   // Describe the pooled result with neutral MI settings, as in file replay.
   final.pvalue = 1.0;
   final.threshold = 0.0;
   final.nullModelFile.clear();
   Matrix matrix;
   collector.finish(pristine, matrix, final);
   Transfac transfac = resolveNetworkTFs(final, pristine);
   finishNetwork(final, pristine, sources, transfac, matrix, {});
}

void runStandard(int argc, char *argv[])
{
   Parameter p = parseParameter(argc, argv);
   std::string device;
#ifdef SJARACNE_ENABLE_CUDA
   if (p.cudaMi)
   {
      device = apmi_cuda::cudaDeviceDescription();
      if (p.cudaSeedCount != 0)
      {
         runCudaSeedBatch(p, device);
         return;
      }
   }
#endif
   if (p.consensusSeedCount != 0)
   {
      runInMemoryConsensus(p, device);
      return;
   }
   if (p.cudaMi)
      std::cout << "[MI] CUDA device: " << device << std::endl;
   std::srand(p.seed);
   // Reject existing-file aliases for explicit outputs before processing.
   // The consensus builder adds manifest raw inputs to this check; the final
   // check in reconstructSeed also covers generated default filenames.
   if (p.rawMi || !p.consensusInputs.empty())
      validateNativeOutputPaths(p, std::vector<std::string>());
   Microarray_Set data;
   readExpressionData(p, data);
   reconstructSeed(p, data);
}

//------------------------------------------------------------------------------------

int main(int argc, char *argv[])
{
   bool displayUsage = false;

   if (argc < 2)
      displayUsage = true;
   else
   {
      std::string firstOption = argv[1];

      if (firstOption == "--help" || firstOption == "--h")
         displayUsage = true;
   }

   if (displayUsage)
   {
      writeUsage(argv[0]);
      return 1;
   }

   try
   {
      if (std::string(argv[1]) == "--cuda-check")
      {
         if (argc != 2)
            throw std::string("Option '--cuda-check' must be used on its own.");
#ifdef SJARACNE_ENABLE_CUDA
         std::cout << apmi_cuda::cudaDeviceDescription() << std::endl;
         return 0;
#else
         throw std::string("CUDA is unavailable in this build. Run 'make -C SJARACNe cuda' "
                           "and use 'sjaracne-cuda.exe'.");
#endif
      }
      runStandard(argc, argv);
   }
   catch (const std::string& s)
   {
      std::cerr << argv[0] << ": " << s << std::endl;
      return 1;
   }
   // Standard-library failures (for example allocation failures) must also
   // reach workflow callers as a failed native process, rather than success.
   catch (const std::exception& error)
   {
      std::cerr << argv[0] << ": " << error.what() << std::endl;
      return 1;
   }

   return 0;
}
