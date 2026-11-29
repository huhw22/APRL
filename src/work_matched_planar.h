#ifndef APRL_WORK_MATCHED_PLANAR_H
#define APRL_WORK_MATCHED_PLANAR_H

#include "forward_planar_orbit.h"
#include "source_coupling_math.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace aprl {
namespace work_matched_planar {

// The caller supplies the grid force gathered with the F3 path adjoint.
// Match its work to the actual endpoint chord, including the external-map
// displacement. Rejections leave both outputs untouched.
inline bool advance(const prescribed_orbit::BoostedPlanarUndulator& planar,
                    RelativisticParticleSI& particle, const FieldVector<Double>& gridE,
                    const FieldVector<Double>& gridB, Double time, Double dt, BorisWork& work)
{
    using source_coupling_math::chargeWork;
    using source_coupling_math::deltaGamma;
    using source_coupling_math::gammaLD;
    using source_coupling_math::momentum;

    if (particle.frozen || particle.leapfrogHalfStep ||
        !(dt > 0.0 && std::isfinite(dt) && std::isfinite(time) &&
          particle.mass > 0.0 && std::isfinite(particle.mass) && std::isfinite(particle.charge)))
        return false;

    const bool gridForce = gridE[0] != 0.0 || gridE[1] != 0.0 || gridE[2] != 0.0
                        || gridB[0] != 0.0 || gridB[1] != 0.0 || gridB[2] != 0.0;
    RelativisticParticleSI trial = particle;
    try {
        if (gridForce) momentum(trial.properVelocity, gridE, gridB, trial.charge, trial.mass, 0.5 * dt);
    } catch (const std::runtime_error&) {
        return false;
    }
    const auto beforeExternal = trial.properVelocity;
    double x[3], u[3];
    for (unsigned axis = 0; axis < 3; ++axis) {
        x[axis] = trial.position[axis];
        u[axis] = trial.properVelocity[axis];
    }
    if (!forward_planar_orbit::advance(planar, x, u, time, dt, trial.charge, trial.mass, SI::c))
        return false;
    for (unsigned axis = 0; axis < 3; ++axis) {
        trial.position[axis] = x[axis];
        trial.properVelocity[axis] = u[axis];
    }
    const long double externalGammaChange = deltaGamma(beforeExternal, trial.properVelocity);
    try {
        if (gridForce) momentum(trial.properVelocity, gridE, gridB, trial.charge, trial.mass, 0.5 * dt);
    } catch (const std::runtime_error&) {
        return false;
    }

    const long double restEnergy = static_cast<long double>(trial.mass) * SI::c * SI::c;
    BorisWork matched;
    matched.gridWork = chargeWork(trial.charge, gridE, particle.position, trial.position);
    matched.prescribedWork = restEnergy * externalGammaChange;
    const long double requiredChange = (matched.gridWork + matched.prescribedWork) / restEnergy;
    const long double rawChange = deltaGamma(particle.properVelocity, trial.properVelocity);
    const long double correction = requiredChange - rawChange;
    const long double rawGamma = gammaLD(trial.properVelocity);
    if (!(std::isfinite(correction) && std::isfinite(rawGamma)))
        return false;

    const long double tolerance = 8.0L * std::numeric_limits<Double>::epsilon()
        * std::max(rawGamma, gammaLD(particle.properVelocity));
    if (std::abs(correction) > tolerance) {
        long double rawMomentum2 = 0.0L, electric2 = 0.0L;
        for (unsigned axis = 0; axis < 3; ++axis) {
            rawMomentum2 += static_cast<long double>(trial.properVelocity[axis]) * trial.properVelocity[axis];
            electric2 += static_cast<long double>(gridE[axis]) * gridE[axis];
        }
        const long double rawKinetic = rawMomentum2 / (1.0L + rawGamma);
        const long double targetKinetic = rawKinetic + correction;
        if (!(rawMomentum2 > 0.0L && targetKinetic >= 0.0L && std::isfinite(targetKinetic)))
            return false;
        const long double rawMomentum = std::sqrt(rawMomentum2);
        const long double targetMomentum = std::sqrt(targetKinetic * (2.0L + targetKinetic));
        const long double electricImpulse = std::abs(static_cast<long double>(trial.charge))
            * dt * std::sqrt(electric2) / (static_cast<long double>(trial.mass) * SI::c);
        const long double momentumChange = std::abs(correction)
            * (2.0L + targetKinetic + rawKinetic) / (targetMomentum + rawMomentum);
        if (!(std::isfinite(electricImpulse) && momentumChange <= electricImpulse))
            return false;
        trial.properVelocity *= targetMomentum / rawMomentum;
    }

    const long double actualChange = deltaGamma(particle.properVelocity, trial.properVelocity);
    if (!(std::abs(actualChange - requiredChange) <= tolerance))
        return false;
    matched.totalDeltaK = restEnergy * actualChange;
    matched.roundoffResidual = matched.totalDeltaK - matched.gridWork - matched.prescribedWork;
    matched.absoluteWork = std::abs(matched.gridWork) + std::abs(matched.prescribedWork);
    particle = trial;
    work = matched;
    return true;
}

} // namespace work_matched_planar
} // namespace aprl

#endif
