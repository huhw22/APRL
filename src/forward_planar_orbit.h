#ifndef APRL_FORWARD_PLANAR_ORBIT_H
#define APRL_FORWARD_PLANAR_ORBIT_H

#include "prescribed_planar_undulator.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define APRL_FORWARD_ORBIT_HD __host__ __device__
#else
#define APRL_FORWARD_ORBIT_HD
#endif

namespace aprl {
namespace forward_planar_orbit {
namespace detail {

constexpr double maximumScaledOffset = 0.05;
constexpr double maximumScaledTransverseStep = 0.002;
constexpr double maximumTransverseMassFraction = 0.002;
constexpr double relativeClockTolerance = 2.0e-8;

APRL_FORWARD_ORBIT_HD inline double coshNearAxis(double scaledOffset)
{
    const double square = scaledOffset * scaledOffset;
    return 1.0 + square * (0.5 + square * (1.0 / 24.0 + square / 720.0));
}

APRL_FORWARD_ORBIT_HD inline double sinhNearAxis(double scaledOffset)
{
    const double square = scaledOffset * scaledOffset;
    return scaledOffset * (1.0 + square * (1.0 / 6.0 + square * (1.0 / 120.0 + square / 5040.0)));
}

struct BodyStep {
    double advance, dx, dy, dUn, cosineEnd;
};

struct Phase {
    double sine, cosine;
};

APRL_FORWARD_ORBIT_HD inline Phase sinCos(double angle)
{
    Phase result{};
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    ::sincos(angle, &result.sine, &result.cosine);
#else
    result = {::sin(angle), ::cos(angle)};
#endif
    return result;
}

APRL_FORWARD_ORBIT_HD inline Phase rotate(Phase start, Phase increment)
{
    return {start.sine * increment.cosine + start.cosine * increment.sine,
            start.cosine * increment.cosine - start.sine * increment.sine};
}

struct CosineIntegrals {
    double first, second, third, fourth;
    Phase end;
};

// One half-increment sincos supplies all four harmonics and the endpoint.
APRL_FORWARD_ORBIT_HD inline CosineIntegrals integrateCosines(Phase start, double advance)
{
    const Phase half = sinCos(0.5 * advance);
    const Phase mid = rotate(start, half);
    const double mid2 = 2.0 * mid.cosine * mid.cosine - 1.0;
    const double mid3 = (2.0 * mid2 - 1.0) * mid.cosine;
    const double mid4 = 2.0 * mid2 * mid2 - 1.0;
    const double half2 = 2.0 * half.cosine * half.cosine - 1.0;
    const double twiceSine = 2.0 * half.sine;
    const double harmonic1 = twiceSine * mid.cosine;
    const double harmonic2 = twiceSine * half.cosine * mid2;
    const double harmonic3 = (twiceSine / 3.0) * (2.0 * half2 + 1.0) * mid3;
    const double harmonic4 = twiceSine * half.cosine * half2 * mid4;
    return {harmonic1, 0.5 * (advance + harmonic2),
            0.25 * (3.0 * harmonic1 + harmonic3),
            0.125 * (3.0 * advance + 4.0 * harmonic2 + harmonic4), rotate(mid, half)};
}

APRL_FORWARD_ORBIT_HD inline bool solveBodyStep(
    Phase start, double predictorCosine, double waveNumber, double maxAdvance,
    double target, double oneMinusBeta, double inverseGamma, double canonical,
    double strength, double offsetMid, double unMid, BodyStep& output)
{
    const double kOffset = waveNumber * offsetMid;
    if (!(::fabs(kOffset) <= maximumScaledOffset))
        return false;

    const double amplitude = strength * coshNearAxis(kOffset);
    const double baseW = 1.0 + unMid * unMid;
    const double w0 = baseW + canonical * canonical;
    const double w1 = 2.0 * canonical * amplitude;
    const double w2 = amplitude * amplitude;
    const double maxTransverse = ::fabs(canonical) + ::fabs(amplitude);
    const double maxW = baseW + maxTransverse * maxTransverse;
    const double inverseGammaSquared = inverseGamma * inverseGamma;
    if (!(maxW * inverseGammaSquared <= maximumTransverseMassFraction))
        return false;

    const double minTransverse = ::fmax(0.0, ::fabs(canonical) - ::fabs(amplitude));
    const double minW = baseW + minTransverse * minTransverse;
    const double lead = 0.5 * inverseGammaSquared;
    const double next = 1.5 * lead * lead;
    const double lowerBound = target / (oneMinusBeta + maxW * (lead + next * maxW));
    const double upperBound = target / (oneMinusBeta + minW * (lead + next * minW));
    double lower = lowerBound;
    double upper = ::fmin(upperBound, maxAdvance);
    if (!(lower <= upper))
        return false;

    const double square0 = w0 * w0;
    const double square1 = 2.0 * w0 * w1;
    const double square2 = w1 * w1 + 2.0 * w0 * w2;
    const double square3 = 2.0 * w1 * w2;
    const double square4 = w2 * w2;
    const double predictedUw = canonical + amplitude * predictorCosine;
    const double predictedW = baseW + predictedUw * predictedUw;
    double advance = target / (oneMinusBeta + predictedW * (lead + next * predictedW));
    // If the body clips the analytic bracket, evaluate its upper limit first.
    advance = upper < upperBound ? upper : ::fmin(upper, ::fmax(lower, advance));

    for (int evaluation = 0; evaluation < 64; ++evaluation) {
        const CosineIntegrals moment = integrateCosines(start, advance);
        const double integratedW = w0 * advance + w1 * moment.first + w2 * moment.second;
        const double integratedSquare = square0 * advance + square1 * moment.first
            + square2 * moment.second + square3 * moment.third + square4 * moment.fourth;
        const double residual = oneMinusBeta * advance + lead * integratedW
            + next * integratedSquare - target;
        if (::fabs(residual) <= relativeClockTolerance * target) {
            const double wUx0 = canonical * w0;
            const double wUx1 = canonical * w1 + amplitude * w0;
            const double wUx2 = canonical * w2 + amplitude * w1;
            const double wUx3 = amplitude * w2;
            const double integratedWUx = wUx0 * advance + wUx1 * moment.first
                + wUx2 * moment.second + wUx3 * moment.third;
            const double integratedWUxCosine = wUx0 * moment.first + wUx1 * moment.second
                + wUx2 * moment.third + wUx3 * moment.fourth;
            const double scale = inverseGamma / waveNumber;
            output = {
                advance,
                scale * (canonical * advance + amplitude * moment.first + lead * integratedWUx),
                scale * unMid * (advance + lead * integratedW),
                -scale * strength * waveNumber * sinhNearAxis(kOffset) *
                    (canonical * moment.first + amplitude * moment.second + lead * integratedWUxCosine),
                moment.end.cosine,
            };
            return true;
        }
        if (evaluation == 0 && upper < upperBound && residual < 0.0)
            return false;

        if (residual < 0.0)
            lower = advance;
        else
            upper = advance;
        const double wEnd = w0 + moment.end.cosine * (w1 + w2 * moment.end.cosine);
        const double slope = oneMinusBeta + wEnd * (lead + next * wEnd);
        const double curvature = -(lead + 2.0 * next * wEnd) * moment.end.sine
            * (w1 + 2.0 * w2 * moment.end.cosine);
        const double halleySlope = slope - 0.5 * (residual / slope) * curvature;
        const double trial = advance - residual / halleySlope;
        advance = evaluation % 4 != 3 && halleySlope > 0.0 && trial > lower && trial < upper
            ? trial : lower + 0.5 * (upper - lower);
    }
    return false;
}

} // namespace detail

// The external subflow cannot leave its relativistic light cone. This
// conservative interval also covers a step that straddles a field edge.
APRL_FORWARD_ORBIT_HD inline bool touchesFringe(
    const prescribed_orbit::BoostedPlanarUndulator& device,
    double zBox, double time, double dt, double lightSpeed)
{
    const auto& magnet = device.magnet;
    if (!(magnet.fringeExtent > 0.0))
        return false;
    const double relativeZ = conservative_orbit::labZ(
        zBox, time, device.boxOrigin, device.labOrigin, device.gamma, device.gammaBetaC)
        - magnet.center[2];
    const double doppler = device.gamma + device.gammaBetaC / lightSpeed;
    const double travel = lightSpeed * dt;
    const double lower = relativeZ - travel / doppler;
    const double upper = relativeZ + travel * doppler;
    return (upper >= -magnet.fringeExtent && lower <= 0.0)
        || (upper >= magnet.length && lower <= magnet.length + magnet.fringeExtent);
}

// Forward analytic body and exact field-free drift. On rejection preserve the
// input state so that the caller can advance the complete interval with Boris.
APRL_FORWARD_ORBIT_HD inline bool advance(
    const prescribed_orbit::BoostedPlanarUndulator& device,
    double (&position)[3], double (&properVelocity)[3], double time, double dt,
    double particleCharge, double particleMass, double lightSpeed)
{
    using namespace detail;
    const auto& magnet = device.magnet;
    if (!(device.enabled() && device.gamma >= 1.0 && dt > 0.0
          && particleMass > 0.0 && lightSpeed > 0.0))
        return false;

    const double relativeZ = conservative_orbit::labZ(
        position[2], time, device.boxOrigin, device.labOrigin, device.gamma, device.gammaBetaC)
        - magnet.center[2];
    const double gammaBeta = device.gammaBetaC / lightSpeed;
    const double doppler = device.gamma + gammaBeta;
    const double distance = lightSpeed * dt;
    const double gammaBox = conservative_orbit::gamma(properVelocity);
    const double drift = distance / gammaBox;
    if (relativeZ + distance * doppler < -magnet.fringeExtent
        || relativeZ - distance / doppler > magnet.length + magnet.fringeExtent) {
        for (int axis = 0; axis < 3; ++axis)
            position[axis] += drift * properVelocity[axis];
        return true;
    }

    const double bodyEnd = magnet.length - magnet.ramp;
    if (!(relativeZ >= magnet.ramp && relativeZ < bodyEnd))
        return false;
    const double k = magnet.waveNumber;
    const double nX = magnet.cosine;
    const double nY = magnet.sine;
    const double positionN = (position[0] - magnet.center[0]) * nX
                           + (position[1] - magnet.center[1]) * nY;
    if (!(::fabs(k * positionN) <= maximumScaledOffset))
        return false;
    const double initialUw = nY * properVelocity[0] - nX * properVelocity[1];
    const double initialUn = nX * properVelocity[0] + nY * properVelocity[1];
    const double transverseMass = 1.0 + initialUw * initialUw + initialUn * initialUn;
    const double initialUz = properVelocity[2];
    const double positiveBox = initialUz >= 0.0
        ? gammaBox + initialUz : transverseMass / (gammaBox - initialUz);
    const double positiveLab = positiveBox * doppler;
    const double negativeLab = transverseMass / positiveLab;
    const double gamma = 0.5 * (positiveLab + negativeLab);
    const double labUz = 0.5 * (positiveLab - negativeLab);
    if (!(gamma >= 20.0 && labUz > 0.0))
        return false;

    const double inverseGamma = 1.0 / gamma;
    const double beta = gammaBeta / device.gamma;
    const double oneMinusBeta = 1.0 / (device.gamma * doppler);
    const Phase start = sinCos(k * relativeZ + magnet.phase);
    const double strength = particleCharge * magnet.peakField / (particleMass * lightSpeed * k);
    const double canonical = initialUw - strength * coshNearAxis(k * positionN) * start.cosine;
    const double target = k * distance / device.gamma;
    const double maxAdvance = (bodyEnd - relativeZ) * k;

    const double etaStart = transverseMass * inverseGamma * inverseGamma;
    const double startSlope = oneMinusBeta + etaStart * (0.5 + 0.375 * etaStart);
    const double predictedAdvance = target / startSlope;
    const double predictedDistance = predictedAdvance / k;
    if (!(predictedDistance > 0.0
          && ::fabs(predictedAdvance * initialUn / labUz) <= maximumScaledTransverseStep))
        return false;
    double offsetMid = positionN + 0.5 * predictedDistance * initialUn / labUz;
    if (!(::fabs(k * offsetMid) <= maximumScaledOffset))
        return false;

    const double predictorCosine = rotate(start, sinCos(0.5 * predictedAdvance)).cosine;
    const double predictorUw = canonical + strength * coshNearAxis(k * offsetMid) * predictorCosine;
    double unMid = initialUn - 0.5 * predictedDistance * strength * k
        * sinhNearAxis(k * offsetMid) * predictorUw * predictorCosine * inverseGamma;

    for (int attempt = 0; attempt < 2; ++attempt) {
        BodyStep step{};
        if (!solveBodyStep(start, predictorCosine, k, maxAdvance, target, oneMinusBeta,
                           inverseGamma, canonical, strength, offsetMid, unMid, step))
            return false;
        const double correctedOffset = positionN + 0.5 * step.dy;
        const double correctedUn = initialUn + 0.5 * step.dUn;
        const double unTolerance = 2.0e-7 * (1.0 + ::fabs(initialUn));
        if (!(::fabs(k * (correctedOffset - offsetMid)) <= 2.0e-7
              && ::fabs(correctedUn - unMid) <= unTolerance)) {
            offsetMid = correctedOffset;
            unMid = correctedUn;
            continue;
        }
        const double endOffset = positionN + step.dy;
        if (!(::fabs(k * endOffset) <= maximumScaledOffset
              && ::fabs(k * step.dy) <= maximumScaledTransverseStep))
            return false;
        const double uw = canonical + strength * coshNearAxis(k * endOffset) * step.cosineEnd;
        const double un = initialUn + step.dUn;
        const double transverseEnd = 1.0 + uw * uw + un * un;
        if (!(transverseEnd * inverseGamma * inverseGamma <= maximumTransverseMassFraction))
            return false;
        const double positiveEnd = (gamma + ::sqrt(gamma * gamma - transverseEnd)) / doppler;
        const double zDisplacement = step.advance / (k * device.gamma) - beta * distance;
        position[0] += nY * step.dx + nX * step.dy;
        position[1] += -nX * step.dx + nY * step.dy;
        position[2] += zDisplacement;
        properVelocity[0] = nY * uw + nX * un;
        properVelocity[1] = -nX * uw + nY * un;
        properVelocity[2] = 0.5 * (positiveEnd - transverseEnd / positiveEnd);
        return true;
    }
    return false;
}

} // namespace forward_planar_orbit
} // namespace aprl

#undef APRL_FORWARD_ORBIT_HD
#endif
