#ifndef APRL_FORWARD_PLANAR_ORBIT_H
#define APRL_FORWARD_PLANAR_ORBIT_H

#include "prescribed_planar_undulator.h"

#define APRL_FORWARD_ORBIT_HD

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
    return {::sin(angle), ::cos(angle)};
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

// Dense diagnostic samples of a completed external-field orbit. The body uses
// the same fixed midpoint and polynomial moments as the accepted full step.
// The unrounded clock is normalized to the full step's accepted duration so
// diagnostic sampling cannot move the endpoints or change the main advance.
struct AcceptedOrbit {
    enum class Path { None, Drift, Body };

    Path path = Path::None;
    double duration = 0.0;
    double beginPosition[3] = {}, endPosition[3] = {};
    double beginVelocity[3] = {}, endVelocity[3] = {};
    double lightSpeed = 0.0, gammaBox = 0.0;
    double waveNumber = 0.0, boostGamma = 0.0, boostBeta = 0.0, doppler = 0.0;
    double gamma = 0.0, inverseGamma = 0.0, oneMinusBeta = 0.0;
    double nX = 0.0, nY = 0.0, initialOffset = 0.0, initialUn = 0.0;
    double strength = 0.0, canonical = 0.0, unMid = 0.0, amplitude = 0.0;
    double scaledOffsetMid = 0.0, advanceEnd = 0.0, clockEnd = 0.0;
    double lead = 0.0, next = 0.0, w0 = 0.0, w1 = 0.0, w2 = 0.0;
    double square0 = 0.0, square1 = 0.0, square2 = 0.0, square3 = 0.0, square4 = 0.0;
    detail::Phase start{};

    APRL_FORWARD_ORBIT_HD void captureStart(const double (&x)[3], const double (&u)[3])
    {
        for (int axis = 0; axis < 3; ++axis) {
            beginPosition[axis] = x[axis];
            beginVelocity[axis] = u[axis];
        }
    }

    APRL_FORWARD_ORBIT_HD void captureEnd(const double (&x)[3], const double (&u)[3])
    {
        for (int axis = 0; axis < 3; ++axis) {
            endPosition[axis] = x[axis];
            endVelocity[axis] = u[axis];
        }
    }

    APRL_FORWARD_ORBIT_HD double integratedTransverseMass(
        double advance, detail::CosineIntegrals moment) const
    {
        return w0 * advance + w1 * moment.first + w2 * moment.second;
    }

    APRL_FORWARD_ORBIT_HD double clock(double advance, detail::CosineIntegrals moment) const
    {
        const double integratedSquare = square0 * advance + square1 * moment.first
            + square2 * moment.second + square3 * moment.third + square4 * moment.fourth;
        return oneMinusBeta * advance + lead * integratedTransverseMass(advance, moment)
            + next * integratedSquare;
    }

    APRL_FORWARD_ORBIT_HD void prepareBody()
    {
        const double inverseGammaSquared = inverseGamma * inverseGamma;
        lead = 0.5 * inverseGammaSquared;
        next = 1.5 * lead * lead;
        amplitude = strength * detail::coshNearAxis(scaledOffsetMid);
        const double baseW = 1.0 + unMid * unMid;
        w0 = baseW + canonical * canonical;
        w1 = 2.0 * canonical * amplitude;
        w2 = amplitude * amplitude;
        square0 = w0 * w0;
        square1 = 2.0 * w0 * w1;
        square2 = w1 * w1 + 2.0 * w0 * w2;
        square3 = 2.0 * w1 * w2;
        square4 = w2 * w2;
        clockEnd = clock(advanceEnd, detail::integrateCosines(start, advanceEnd));
    }

    APRL_FORWARD_ORBIT_HD bool isDrift() const { return path == Path::Drift; }

    // Elapsed time is in the computational frame, measured from the start
    // of this external step. Motion due to the self-field kicks is recorded
    // separately by the caller.
    APRL_FORWARD_ORBIT_HD bool sample(double elapsedBox, double (&x)[3], double (&u)[3]) const
    {
        if (path == Path::None || !(elapsedBox >= 0.0 && elapsedBox <= duration))
            return false;
        if (elapsedBox == 0.0 || elapsedBox == duration) {
            const bool atEnd = elapsedBox == duration;
            for (int axis = 0; axis < 3; ++axis) {
                x[axis] = atEnd ? endPosition[axis] : beginPosition[axis];
                u[axis] = atEnd ? endVelocity[axis] : beginVelocity[axis];
            }
            return true;
        }
        if (isDrift()) {
            const double drift = (lightSpeed * elapsedBox) / gammaBox;
            for (int axis = 0; axis < 3; ++axis) {
                x[axis] = beginPosition[axis] + drift * beginVelocity[axis];
                u[axis] = beginVelocity[axis];
            }
            return true;
        }

        const double fraction = elapsedBox / duration;
        const double target = clockEnd * fraction;
        double lower = 0.0;
        double upper = advanceEnd;
        double advance = advanceEnd * fraction;
        detail::CosineIntegrals moment{};
        bool converged = false;
        for (int evaluation = 0; evaluation < 64; ++evaluation) {
            moment = detail::integrateCosines(start, advance);
            const double residual = clock(advance, moment) - target;
            if (::fabs(residual) <= 4.0e-15 * target) {
                converged = true;
                break;
            }
            if (residual < 0.0)
                lower = advance;
            else
                upper = advance;
            const double wEnd = w0 + moment.end.cosine * (w1 + w2 * moment.end.cosine);
            const double slope = oneMinusBeta + wEnd * (lead + next * wEnd);
            const double trial = advance - residual / slope;
            advance = trial > lower && trial < upper ? trial : lower + 0.5 * (upper - lower);
        }
        if (!converged)
            return false;

        const double wUx0 = canonical * w0;
        const double wUx1 = canonical * w1 + amplitude * w0;
        const double wUx2 = canonical * w2 + amplitude * w1;
        const double wUx3 = amplitude * w2;
        const double integratedWUx = wUx0 * advance + wUx1 * moment.first
            + wUx2 * moment.second + wUx3 * moment.third;
        const double integratedWUxCosine = wUx0 * moment.first + wUx1 * moment.second
            + wUx2 * moment.third + wUx3 * moment.fourth;
        const double scale = inverseGamma / waveNumber;
        const double dx = scale * (canonical * advance + amplitude * moment.first + lead * integratedWUx);
        const double dy = scale * unMid * (advance + lead * integratedTransverseMass(advance, moment));
        const double dUn = -scale * strength * waveNumber * detail::sinhNearAxis(scaledOffsetMid)
            * (canonical * moment.first + amplitude * moment.second + lead * integratedWUxCosine);
        const double uw = canonical + strength * detail::coshNearAxis(waveNumber * (initialOffset + dy))
            * moment.end.cosine;
        const double un = initialUn + dUn;
        const double transverseMass = 1.0 + uw * uw + un * un;
        if (!(transverseMass < gamma * gamma))
            return false;
        const double positive = (gamma + ::sqrt(gamma * gamma - transverseMass)) / doppler;
        x[0] = beginPosition[0] + (nY * dx + nX * dy);
        x[1] = beginPosition[1] + (-nX * dx + nY * dy);
        x[2] = beginPosition[2] + (advance / (waveNumber * boostGamma)
            - boostBeta * (lightSpeed * elapsedBox));
        u[0] = nY * uw + nX * un;
        u[1] = -nX * uw + nY * un;
        u[2] = 0.5 * (positive - transverseMass / positive);
        return true;
    }
};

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
    double particleCharge, double particleMass, double lightSpeed,
    AcceptedOrbit* trace = nullptr)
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
        if (trace)
            trace->captureStart(position, properVelocity);
        for (int axis = 0; axis < 3; ++axis)
            position[axis] += drift * properVelocity[axis];
        if (trace) {
            trace->duration = dt;
            trace->lightSpeed = lightSpeed;
            trace->gammaBox = gammaBox;
            trace->captureEnd(position, properVelocity);
            trace->path = AcceptedOrbit::Path::Drift;
        }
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
        if (trace)
            trace->captureStart(position, properVelocity);
        position[0] += nY * step.dx + nX * step.dy;
        position[1] += -nX * step.dx + nY * step.dy;
        position[2] += zDisplacement;
        properVelocity[0] = nY * uw + nX * un;
        properVelocity[1] = -nX * uw + nY * un;
        properVelocity[2] = 0.5 * (positiveEnd - transverseEnd / positiveEnd);
        if (trace) {
            trace->duration = dt;
            trace->lightSpeed = lightSpeed;
            trace->waveNumber = k;
            trace->boostGamma = device.gamma;
            trace->boostBeta = beta;
            trace->doppler = doppler;
            trace->gamma = gamma;
            trace->inverseGamma = inverseGamma;
            trace->oneMinusBeta = oneMinusBeta;
            trace->nX = nX;
            trace->nY = nY;
            trace->initialOffset = positionN;
            trace->initialUn = initialUn;
            trace->strength = strength;
            trace->canonical = canonical;
            trace->unMid = unMid;
            trace->scaledOffsetMid = k * offsetMid;
            trace->advanceEnd = step.advance;
            trace->start = start;
            trace->prepareBody();
            trace->captureEnd(position, properVelocity);
            trace->path = AcceptedOrbit::Path::Body;
        }
        return true;
    }
    return false;
}

} // namespace forward_planar_orbit
} // namespace aprl

#undef APRL_FORWARD_ORBIT_HD
#endif
