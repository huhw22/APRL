#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include "config.h"

namespace {
void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
aprl::SimulationConfig load(const std::string& source,
                            const std::string& options) {
  std::string text = source;
  const std::size_t at = text.find("mesh:\n");
  require(at != std::string::npos, "Missing mesh in policy fixture");
  text.insert(at + 6, options);
  std::ofstream out("algorithm-policy.yaml");
  out << text;
  out.close();
  return aprl::YamlConfigLoader::loadFile("algorithm-policy.yaml");
}
void check(const aprl::MeshConfig& mesh, bool quintic) {
  require(mesh.conservativeSourceCoupling, "Matched source coupling was disabled");
  require(mesh.transverseXBinomial3 == !quintic, "Unexpected default transverse kernel");
  require(!mesh.longitudinalNotch, "Retired seven-point kernel enabled");
  require(mesh.longitudinalQuintic == quintic &&
          mesh.longitudinalBinomial3 == !quintic,
          "Expected exactly one supported kernel");
}
void reject(const std::string& source, const std::string& options,
            const std::string& message) {
  bool rejected = false;
  try { load(source, options); }
  catch (const std::exception& error) {
    rejected = std::string(error.what()).find(message) != std::string::npos;
  }
  require(rejected, "Retired/invalid algorithm did not produce the expected error: " + options);
}

void checkScreenWindow(const std::string& source) {
  const std::string screen=source+"\nradiation_screen:\n"
    "  output_file: wave.h5\n  nx: 1\n  ny: 1\n  x0_m: 0\n  y0_m: 0\n"
    "  dx_m: 1\n  dy_m: 1\n  z_m: 0.5\n";
  const std::string frequencies="  frequencies_hz: [0, 1.0e12]\n";
  const std::string window="  time_start_s: 0\n  time_step_s: 1.0e-15\n  time_bins: 32\n";
  const auto wave=load(screen+window,"").radiationScreen;
  const auto oldCard=load(screen+frequencies+window,"").radiationScreen;
  require(wave.nt==32 && wave.frequenciesHz.empty(),"Time-only screen card failed");
  require(oldCard.nt==wave.nt && oldCard.frequenciesHz==std::vector<double>({0.,1.e12}),
          "Existing screen card lost its offline frequency requests");
  reject(screen+frequencies,"","requires time_start_s, time_step_s and time_bins");
  require(load(screen+frequencies+"  enabled: false\n","").radiationScreenFile.empty(),
          "Disabled screen unexpectedly requires an arrival window");
}
}

int main(int argc, char** argv) {
  try {
    require(argc == 2, "Usage: algorithm_policy_checks <valid-card>");
    std::ifstream in(argv[1]);
    require(bool(in), "Cannot open policy fixture");
    const std::string source((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
    checkScreenWindow(source);
    check(aprl::MeshConfig(), false);
    check(load(source, "").mesh, false);
    using aprl::SourceTimeIntegrator;
    require(aprl::MeshConfig().sourceTimeIntegrator == SourceTimeIntegrator::MidpointConverged &&
            load(source, "").mesh.sourceTimeIntegrator == SourceTimeIntegrator::MidpointConverged,
            "An older card without a source time integrator should retain converged midpoint");
    const auto legacy = load(source, "  particle_coupling: conservative-source\n"
                                     "  longitudinal_shape: linear-binomial3\n").mesh;
    check(legacy, false);
    require(legacy.sourceTimeIntegrator == SourceTimeIntegrator::MidpointConverged,
            "Existing conservative-source card lost converged midpoint");
    require(load(source, "  particle_coupling: conservative-source\n"
                         "  source_time_integrator: auto\n")
              .mesh.sourceTimeIntegrator == SourceTimeIntegrator::Auto,
            "Explicit auto should override the legacy selector");
    require(load(source, "  particle_coupling: conservative-source\n"
                         "  source_time_integrator: midpoint-two\n")
              .mesh.sourceTimeIntegrator == SourceTimeIntegrator::MidpointTwo,
            "Explicit midpoint-two should override the legacy selector");
    require(load(source, "  source_time_integrator: staggered-boris\n")
              .mesh.sourceTimeIntegrator == SourceTimeIntegrator::StaggeredBoris,
            "Explicit staggered Boris selection was ignored");
    require(load(source, "  source_time_integrator: midpoint-converged\n")
              .mesh.sourceTimeIntegrator == SourceTimeIntegrator::MidpointConverged,
            "Explicit converged midpoint selection was ignored");
    reject(source, "  source_time_integrator: invalid\n", "source_time_integrator must be");
    const std::string analytic = "  undulator_particle_pusher: forward-analytic\n";
    const std::string fringeLimit = "  undulator_fringe_max_substep_s: ";
    require(load(source, analytic).mesh.sourceTimeIntegrator == SourceTimeIntegrator::Auto,
            "Selecting the analytic pusher alone should use the automatic integrator");
    require(load(source, analytic).mesh.undulatorFringeMaxSubstepS == 0.0,
            "Omitting the fringe step limit should keep the legacy policy");
    require(load(source, analytic + fringeLimit + "1.5e-16\n")
              .mesh.undulatorFringeMaxSubstepS == 1.5e-16,
            "The fringe step limit must be interpreted in seconds");
    reject(source, fringeLimit + "1.5e-16\n", "requires undulator_particle_pusher: forward-analytic");
    reject(source, analytic + fringeLimit + "0\n", "must be positive");
    reject(source, analytic + fringeLimit + "-1.5e-16\n", "must be positive");
    reject(source, analytic + fringeLimit + ".inf\n", "must be finite");
    reject(source, analytic + fringeLimit + ".nan\n", "must be finite");
    check(load(source, "  longitudinal_shape: quintic-compensated\n").mesh, true);
    require(!load(source, "  transverse_x_shape: linear\n").mesh.transverseXBinomial3,
            "Explicit linear x basis was ignored");
    reject(source, "  transverse_x_shape: invalid\n", "transverse_x_shape must be");
    reject(source, "  longitudinal_shape: quintic-compensated\n  transverse_x_shape: linear-binomial3\n",
           "requires conservative-source and longitudinal_shape");
    reject(source, "  particle_coupling: boris\n", "source_time_integrator: staggered-boris");
    reject(source, "  particle_coupling: invalid\n", "particle_coupling accepts only");
    reject(source, "  longitudinal_shape: linear\n", "no longer supported");
    reject(source, "  longitudinal_shape: linear-notch\n", "no longer supported");
    reject(source, "  longitudinal_shape: invalid\n", "APRL 2.1 longitudinal_shape");
    std::string filtered = source;
    const std::size_t at = filtered.find("current_filter: none");
    require(at != std::string::npos, "Missing filter in policy fixture");
    filtered.replace(at, std::string("current_filter: none").size(),
                     "current_filter: compensated-bilinear");
    reject(filtered, "", "APRL 2.1 requires current_filter: none");
    std::cout << "Algorithm defaults, source time integrators, and retired-option rejection passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
