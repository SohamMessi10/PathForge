// Sensitivities of option prices, estimated on the same paths as the price.
#pragma once

#include <cstdint>

#include "mcpricer/european.hpp"
#include "mcpricer/path_dependent.hpp"

namespace mcpricer {

struct Estimate {
    double value;
    double std_error;
};

// All discounted. vega is per 1.0 of vol and rho per 1.0 of rate.
struct GreeksResult {
    Estimate price;
    Estimate delta;
    Estimate gamma;
    Estimate vega;
    Estimate rho;
    std::uint64_t n_paths;
    double elapsed_seconds;
};

// Greeks of a European call or put under GBM, by differentiating the payoff along each path.
// Throws std::invalid_argument on invalid input.
GreeksResult greeks_european(const EuropeanOption& option, const McConfig& config);

// Greeks of a cash-or-nothing option, which pays 1 if S_T ends beyond the strike. Its payoff
// jumps, so these differentiate the density of S_T instead of the payoff.
GreeksResult greeks_digital(const EuropeanOption& option, const McConfig& config);

// Greeks of an Asian option, along the paths. Gamma's standard error grows with n_steps,
// because its score uses only the first time step.
GreeksResult greeks_asian(const AsianOption& option, const McConfig& config);

// Greeks of an up-and-out option by the likelihood ratio of the whole path, because a knock-out
// is a jump. The standard errors grow with n_steps.
GreeksResult greeks_up_and_out(const UpAndOutOption& option, const McConfig& config);

}  // namespace mcpricer
