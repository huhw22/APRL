#include <exception>
#include <iostream>
#include <string>

#include <mpi.h>

#include "config.h"
#include "gpu_runtime.h"
#include "compute_threads.h"
#include "runtime_control.h"
#include "runtime_util.h"
#include "shutdown_watchdog.h"
#include "simulation.h"
#include "teardown_trace.h"

#ifndef APRL_VERSION
#define APRL_VERSION "unknown"
#endif

int main(int argc, char** argv)
{
  if (argc == 2 && std::string(argv[1]) == "--version")
    {
      std::cout << "APRL " << APRL_VERSION << std::endl;
      return 0;
    }
  if (argc == 2 && (std::string(argv[1]) == "--help" ||
                    std::string(argv[1]) == "-h"))
    {
      std::cout << "APRL " << APRL_VERSION << "\nUsage: aprl <configuration.yaml>\n"
        "APRL_USE_GPU=1 selects accelerators in a CUDA or HIP build.\n"
        "Source time integration (mesh.source_time_integrator):\n"
        "  auto                 prefer staggered Boris on supported configurations\n"
        "  staggered-boris      explicit half-step momentum and charge-matched current\n"
        "  midpoint-two         two midpoint coupling trials\n"
        "  midpoint-converged   original midpoint stopping tolerance\n"
        "Source shapes (mesh.longitudinal_shape): linear-binomial3 (default) or quintic-compensated.\n"
        "The three-point kernel also smooths x by default (mesh.transverse_x_shape).\n"
        "Moving-window CPML startup: standard, osiris or left-20056 (prepared inputs).\n";
      return 0;
    }
  int providedThreadLevel = MPI_THREAD_SINGLE;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED,
                  &providedThreadLevel);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  aprl::initializeTeardownTrace(rank);
  aprl::initializeShutdownWatchdog(
    rank, providedThreadLevel >= MPI_THREAD_FUNNELED);

  if (argc != 2)
    {
      if (rank == 0)
        std::cerr << "Usage: aprl <configuration.yaml>" << std::endl;
      aprl::logTeardownTrace("mpi-finalize-enter");
      aprl::armShutdownWatchdogForFinalize("mpi-finalize");
      MPI_Finalize();
      aprl::disarmShutdownWatchdog();
      aprl::shutdownShutdownWatchdog();
      // Use only cached process data and the monotonic process clock here:
      // MPI calls are invalid after MPI_Finalize returns.
      aprl::logTeardownTrace("mpi-finalize-complete");
      return 1;
    }

  const double start = MPI_Wtime();
  try
    {
      const int useGpu = aprl::gpu::enabled() ? 1 : 0;
      int requestedRanks = 0, worldSize = 0;
      MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
      MPI_Allreduce(&useGpu, &requestedRanks, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
      if (requestedRanks != 0 && requestedRanks != worldSize)
        throw std::runtime_error("APRL_USE_GPU must agree across MPI ranks");
      if (useGpu)
        {
          MPI_Comm local;
          MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
          int localRank = 0;
          MPI_Comm_rank(local, &localRank);
          MPI_Comm_free(&local);
          const std::string device = aprl::gpu::configureForRank(localRank);
          aprl::logRoot(MPI_COMM_WORLD, "GPU selected on rank 0: " + device);
        }
      aprl::configureComputeThreads(providedThreadLevel);
      aprl::SimulationConfig config =
        aprl::YamlConfigLoader::loadFile(argv[1]);
      aprl::configureShutdownWatchdog(
        config.runtime.shutdownWatchdogEnabled,
        config.runtime.shutdownWatchdogTimeoutSeconds,
        config.runtime.shutdownWatchdogFinalizeTimeoutSeconds);
      config.runtime.shutdownWatchdogEnabled =
        aprl::shutdownWatchdogOperational();
      if (config.runtime.interactive())
        aprl::RuntimeControl::installSignalHandlers();

      aprl::logRoot(MPI_COMM_WORLD,
        "APRL " APRL_VERSION " — Accelerator Particles and Radiation in Lorentz Frames");
      aprl::logRoot(MPI_COMM_WORLD,
        "Compute threads per MPI rank: " +
        std::to_string(aprl::computeThreadCount()) +
        "; MPI and HDF5 calls stay on the initialization thread.");
      aprl::logRoot(MPI_COMM_WORLD,
        std::string("Shutdown watchdog: enabled=") +
        (config.runtime.shutdownWatchdogEnabled ? "true" : "false") +
        ", timeout=" +
        std::to_string(config.runtime.shutdownWatchdogTimeoutSeconds) +
        " s, finalize_timeout_seconds=" +
        std::to_string(
          config.runtime.shutdownWatchdogFinalizeTimeoutSeconds) +
        " s; guards final MPI/runtime teardown only, not physical stepping "
        "or the normal explicit HDF5 output-close phase.");
      {
        aprl::Simulation simulation(config, MPI_COMM_WORLD);
        try
          {
            simulation.solve();
            if (useGpu)
              {
                const auto usage=aprl::gpu::resourceUsage();
                const unsigned long long local[]={aprl::gpu::launchCount(),usage.uploadBytes,
                  usage.downloadBytes,usage.uploads,usage.downloads};
                unsigned long long total[5]={},peak=0;
                const unsigned long long localPeak=usage.peakAllocated;
                MPI_Reduce(local,total,5,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,MPI_COMM_WORLD);
                MPI_Reduce(&localPeak,&peak,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,0,MPI_COMM_WORLD);
                if (rank==0) {
                  std::cout << "GPU kernel launches across ranks: " << total[0] << '\n'
                            << "[gpu-resources] max_rank_array_peak_bytes=" << peak
                            << " h2d_bytes=" << total[1] << " d2h_bytes=" << total[2]
                            << " h2d_calls=" << total[3] << " d2h_calls=" << total[4] << std::endl;
                }
              }

            if (rank == 0)
              std::cout << "Elapsed wall time [s]: "
                        << (MPI_Wtime() - start) << std::endl;
          }
        catch (...)
          {
            /* Stack unwinding destroys simulation before the outer catch can
             * call MPI_Abort, so guard that exceptional destructor too. */
            aprl::logTeardownTrace("simulation-destructor-enter");
            aprl::armShutdownWatchdog("simulation-destructor");
            throw;
          }
        aprl::logTeardownTrace("simulation-destructor-enter");
        aprl::armShutdownWatchdog("simulation-destructor");
      }
      aprl::disarmShutdownWatchdog();
      aprl::logTeardownTrace("simulation-destructor-complete");
    }
  catch (const std::exception& error)
    {
      aprl::armShutdownWatchdog("exception-report-and-mpi-abort");
      aprl::logTeardownTrace("exception-handler-enter");
      std::cerr << "Simulation failure on MPI rank " << rank
                << ": " << error.what() << std::endl;
      aprl::logTeardownTrace("mpi-abort-enter");
      aprl::armShutdownWatchdog("mpi-abort");
      MPI_Abort(MPI_COMM_WORLD, 1);
      aprl::disarmShutdownWatchdog();
      aprl::shutdownShutdownWatchdog();
      return 1;
    }

  /* Do not let a rank start the short MPI_Finalize timeout while a slower
   * peer is still closing output or destroying Simulation.  This readiness
   * collective runs only after every local scientific close has completed
   * and retains the longer general teardown timeout. */
  aprl::logTeardownTrace("finalize-readiness-sync-enter");
  aprl::armShutdownWatchdog("finalize-readiness-sync");
  MPI_Barrier(MPI_COMM_WORLD);
  aprl::disarmShutdownWatchdog();
  aprl::logTeardownTrace("finalize-readiness-sync-complete");

  aprl::logTeardownTrace("mpi-finalize-enter");
  aprl::armShutdownWatchdogForFinalize("mpi-finalize");
  MPI_Finalize();
  aprl::disarmShutdownWatchdog();
  aprl::shutdownShutdownWatchdog();
  // Do not query MPI state, rank, host identity, or MPI_Wtime after finalize.
  aprl::logTeardownTrace("mpi-finalize-complete");
  return 0;
}
