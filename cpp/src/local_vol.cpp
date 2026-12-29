#include "mcpricer/local_vol.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "mcpricer/normal.hpp"
#include "mcpricer/parallel.hpp"
#include "mcpricer/path_dependent.hpp"
#include "mcpricer/rng.hpp"
#include "mcpricer/stats.hpp"
#include "mcpricer/validate.hpp"

namespace mcpricer {

namespace {

void validate(const LocalVolModel& m, const std::vector<PathContract>& contracts,
              double control_vol, const McConfig& config) {
    validate_paths_and_threads(config);
    require(config.n_paths >= 3, "n_paths must be at least 3");
    require(!config.antithetic, "antithetic=True is not supported for local volatility");
    require(std::isfinite(m.k_min) && std::isfinite(m.k_max) && m.k_min < m.k_max,
            "k_min must be below k_max and both finite");
    require(m.n_k >= 2, "the volatility grid needs at least 2 points in k");
    const std::size_t n = m.times.size();
    require(n >= 1 && n <= static_cast<std::size_t>(kMaxSteps),
            "the number of steps must be between 1 and 100000");
    require(m.forwards.size() == n && m.discounts.size() == n,
            "times, forwards and discounts must have the same length");
    require(m.vols.size() == n * static_cast<std::size_t>(m.n_k),
            "vols must have one row of n_k values per step");
    double previous = 0.0;
    for (const double t : m.times) {
        require(t > previous && std::isfinite(t), "times must be positive and increasing");
        previous = t;
    }
    require(std::all_of(m.forwards.begin(), m.forwards.end(), positive_finite),
            "forwards must be positive and finite");
    require(std::all_of(m.discounts.begin(), m.discounts.end(), positive_finite),
            "discounts must be positive and finite");
    require(std::all_of(m.vols.begin(), m.vols.end(), positive_finite),
            "vols must be positive and finite");
    require(control_vol >= 0.0 && std::isfinite(control_vol),
            "control_vol must be non-negative and finite (0 means no control variate)");
    require(!contracts.empty(), "there must be at least one contract");
    for (const PathContract& c : contracts) {
        require(positive_finite(c.strike), "strike must be positive and finite");
        require(c.expiry_step >= 0 && static_cast<std::size_t>(c.expiry_step) < n,
                "expiry_step must be a valid step");
        require(c.monitor_every >= 1 && (c.expiry_step + 1) % c.monitor_every == 0,
                "monitoring dates must end at expiry");
        require(c.payoff != PathPayoff::UpAndOut || positive_finite(c.barrier),
                "barrier must be positive and finite");
    }
}

double intrinsic(OptionType type, double strike, double s) noexcept {
    return type == OptionType::Call ? std::max(s - strike, 0.0) : std::max(strike - s, 0.0);
}

// Undiscounted Black price: the exact mean of the control variate.
double black(OptionType type, double forward, double strike, double sd) {
    const auto cdf = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
    const double d1 = std::log(forward / strike) / sd + 0.5 * sd;
    const double d2 = d1 - sd;
    return type == OptionType::Call ? forward * cdf(d1) - strike * cdf(d2)
                                    : strike * cdf(-d2) - forward * cdf(-d1);
}

// Statistics for every contract: x is the control payoff, y the contract's.
struct ContractStats {
    std::vector<CovStats> each;

    void merge(const ContractStats& other) {
        if (each.empty()) {
            each = other.each;
            return;
        }
        for (std::size_t i = 0; i < each.size(); ++i) {
            each[i].merge(other.each[i]);
        }
    }
};

struct Simulation {
    const LocalVolModel& model;
    const std::vector<PathContract>& contracts;
    double control_vol;
    std::vector<double> dt;
    std::vector<double> sqrt_dt;
    double per_k;  // grid cells per unit of k
    int last_step = 0;
    bool path_dependent = false;

    Simulation(const LocalVolModel& m, const std::vector<PathContract>& c, double vol)
        : model(m), contracts(c), control_vol(vol), per_k((m.n_k - 1) / (m.k_max - m.k_min)) {
        double previous = 0.0;
        for (const double t : m.times) {
            dt.push_back(t - previous);
            sqrt_dt.push_back(std::sqrt(t - previous));
            previous = t;
        }
        for (const PathContract& one : c) {
            last_step = std::max(last_step, one.expiry_step);
            path_dependent = path_dependent || one.payoff != PathPayoff::Vanilla;
        }
    }

    double vol(std::size_t step, double x) const noexcept {
        const double* row = model.vols.data() + step * static_cast<std::size_t>(model.n_k);
        const double at = (x - model.k_min) * per_k;
        if (!(at > 0.0)) {
            return row[0];
        }
        if (at >= static_cast<double>(model.n_k - 1)) {
            return row[model.n_k - 1];
        }
        const auto cell = static_cast<std::size_t>(at);
        const double weight = at - static_cast<double>(cell);
        return row[cell] + weight * (row[cell + 1] - row[cell]);
    }

    // The vectors below are the only allocations. Running out of memory here ends the program.
    ContractStats chunk(std::uint64_t seed, std::uint64_t index, std::uint64_t count) const noexcept {
        auto rng = chunk_generator(seed, index);
        const std::size_t n = contracts.size();
        ContractStats stats{std::vector<CovStats>(n)};
        std::vector<double> sums(n);
        std::vector<char> alive(n);
        for (std::uint64_t path = 0; path < count; ++path) {
            std::fill(sums.begin(), sums.end(), 0.0);
            std::fill(alive.begin(), alive.end(), char{1});
            double x = 0.0;
            double flat = 0.0;  // the control's own log(S / F)
            for (int step = 0; step <= last_step; ++step) {
                const auto i = static_cast<std::size_t>(step);
                const double z = inv_norm_cdf(rng.uniform_open());
                const double sd = vol(i, x) * sqrt_dt[i];
                x += sd * (z - 0.5 * sd);
                const double flat_sd = control_vol * sqrt_dt[i];
                flat += flat_sd * (z - 0.5 * flat_sd);
                if (path_dependent || expires[i] != 0) {
                    observe(step, model.forwards[i] * std::exp(x), flat, sums, alive, stats);
                }
            }
        }
        return stats;
    }

    void observe(int step, double s, double flat, std::vector<double>& sums,
                 std::vector<char>& alive, ContractStats& stats) const noexcept {
        for (std::size_t c = 0; c < contracts.size(); ++c) {
            const PathContract& one = contracts[c];
            if (step > one.expiry_step) {
                continue;
            }
            if (one.payoff != PathPayoff::Vanilla && (step + 1) % one.monitor_every == 0) {
                sums[c] += s;
                alive[c] = static_cast<char>(alive[c] != 0 && s < one.barrier);
            }
            if (step < one.expiry_step) {
                continue;
            }
            double payoff = 0.0;
            if (one.payoff == PathPayoff::ArithmeticAsian) {
                const double dates = (step + 1) / one.monitor_every;
                payoff = intrinsic(one.type, one.strike, sums[c] / dates);
            } else if (one.payoff == PathPayoff::Vanilla || alive[c] != 0) {
                payoff = intrinsic(one.type, one.strike, s);
            }
            const double control_s =
                model.forwards[static_cast<std::size_t>(step)] * std::exp(flat);
            stats.each[c].add(control_vol > 0.0 ? intrinsic(one.type, one.strike, control_s) : 0.0,
                              payoff);
        }
    }

    std::vector<char> expires;  // does any contract expire at this step?
};

}  // namespace

std::vector<PricingResult> price_local_vol(const LocalVolModel& model,
                                           const std::vector<PathContract>& contracts,
                                           double control_vol, const McConfig& config) {
    validate(model, contracts, control_vol, config);
    const auto start = std::chrono::steady_clock::now();

    Simulation simulation(model, contracts, control_vol);
    simulation.expires.assign(model.times.size(), char{0});
    for (const PathContract& c : contracts) {
        simulation.expires[static_cast<std::size_t>(c.expiry_step)] = 1;
    }
    const auto n_paths = static_cast<std::uint64_t>(config.n_paths);
    const std::uint64_t n_chunks = (n_paths + kPathsPerChunk - 1) / kPathsPerChunk;
    const ContractStats total = run_chunks(
        n_chunks, resolve_thread_count(config.n_threads, n_chunks),
        [&](std::uint64_t chunk) noexcept {
            return simulation.chunk(config.seed, chunk,
                                    std::min(kPathsPerChunk, n_paths - chunk * kPathsPerChunk));
        });

    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::vector<PricingResult> results;
    for (std::size_t c = 0; c < contracts.size(); ++c) {
        const PathContract& one = contracts[c];
        const auto step = static_cast<std::size_t>(one.expiry_step);
        const double exact =
            control_vol > 0.0 ? black(one.type, model.forwards[step], one.strike,
                                      control_vol * std::sqrt(model.times[step]))
                              : 0.0;
        const auto e = total.each[c].control_variate(exact);
        results.push_back({model.discounts[step] * e.mean,
                           model.discounts[step] *
                               std::sqrt(e.variance / static_cast<double>(n_paths)),
                           n_paths, elapsed.count()});
    }
    return results;
}

}  // namespace mcpricer
