// Options on a path simulated under local volatility, in forward coordinates.
#pragma once

#include <cstdint>
#include <vector>

#include "mcpricer/european.hpp"
#include "mcpricer/result.hpp"

namespace mcpricer {

// x = log(S_t / F(0, t)) follows dx = -sigma(x, t)^2 / 2 dt + sigma(x, t) dW, x_0 = 0. Rates and
// dividends enter only through the forwards, so S_t = F(0, t) exp(x_t).
//
// Step i goes from times[i-1] (0 for i = 0) to times[i] and uses row i of `vols`: sigma on n_k
// equally spaced points of [k_min, k_max], linear in between and constant outside.
struct LocalVolModel {
    double k_min;
    double k_max;
    int n_k;
    std::vector<double> times;
    std::vector<double> forwards;   // F(0, times[i])
    std::vector<double> discounts;  // discount factor to times[i]
    std::vector<double> vols;       // times.size() rows of n_k
};

enum class PathPayoff { Vanilla, ArithmeticAsian, UpAndOut };

struct PathContract {
    PathPayoff payoff;
    OptionType type;
    double strike;
    double barrier;    // UpAndOut only: pays 0 if S >= barrier at a monitoring date
    int expiry_step;   // pays at times[expiry_step]
    int monitor_every; // Asian and barrier: dates are every this many steps, ending at expiry
};

// Prices every contract on the same paths. control_vol > 0 adds a control variate to each: the
// vanilla with the same strike and expiry on a constant-vol path driven by the same normals,
// whose price is exact. The results are bit-identical for any n_threads.
std::vector<PricingResult> price_local_vol(const LocalVolModel& model,
                                           const std::vector<PathContract>& contracts,
                                           double control_vol, const McConfig& config);

}  // namespace mcpricer
