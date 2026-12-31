// Monte Carlo Greeks without re-pricing at bumped inputs.
//
// Pathwise: hold Z fixed and differentiate the discounted payoff itself. Valid when the payoff
// is continuous in the input, which a call or put is, since it has a kink but no jump.
// Likelihood ratio: hold S_T fixed and differentiate its density. The payoff is only multiplied
// by a score, so it may jump, as a digital's does.
// References: Glasserman, Monte Carlo Methods in Financial Engineering, sections 7.2 and 7.3.
#include "mcpricer/greeks.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>

#include "mcpricer/normal.hpp"
#include "mcpricer/parallel.hpp"
#include "mcpricer/rng.hpp"
#include "mcpricer/stats.hpp"
#include "mcpricer/validate.hpp"

namespace mcpricer {

namespace {

using Clock = std::chrono::steady_clock;

enum Index : std::size_t { kPrice, kDelta, kGamma, kVega, kRho, kCount };
using Sample = std::array<double, kCount>;

// One RunningStats per quantity, all from the same paths.
struct GreekStats {
    std::array<RunningStats, kCount> each;

    void add(const Sample& sample) noexcept {
        for (std::size_t i = 0; i < kCount; ++i) {
            each[i].add(sample[i]);
        }
    }
    void merge(const GreekStats& other) noexcept {
        for (std::size_t i = 0; i < kCount; ++i) {
            each[i].merge(other.each[i]);
        }
    }
};

void validate_steps(int n_steps) {
    require(n_steps >= 1 && n_steps <= kMaxSteps, "n_steps must be between 1 and 100000");
}

void validate_config(const McConfig& config) {
    validate_paths_and_threads(config);
    require(!config.antithetic, "antithetic=True is not supported for Greeks");
    require(!config.control_variate, "control_variate=True is not supported for Greeks");
}

// Runs sample_path(rng) once per path. Each chunk's numbers depend only on (seed, chunk), and
// chunks are merged in order, so the result has the same bits for any thread count.
template <class SamplePath>
GreeksResult run(const McConfig& config, double discount, const SamplePath& sample_path) {
    const auto start = Clock::now();
    const auto n_paths = static_cast<std::uint64_t>(config.n_paths);
    const std::uint64_t n_chunks = (n_paths + kPathsPerChunk - 1) / kPathsPerChunk;
    const unsigned n_threads = resolve_thread_count(config.n_threads, n_chunks);

    const GreekStats stats = run_chunks(n_chunks, n_threads, [&](std::uint64_t chunk) noexcept {
        auto rng = chunk_generator(config.seed, chunk);
        const std::uint64_t count = std::min(kPathsPerChunk, n_paths - chunk * kPathsPerChunk);
        GreekStats partial;
        for (std::uint64_t i = 0; i < count; ++i) {
            partial.add(sample_path(rng));
        }
        return partial;
    });

    const auto estimate = [&](Index i) {
        const RunningStats& s = stats.each[i];
        return Estimate{discount * s.mean,
                        discount * std::sqrt(s.variance() / static_cast<double>(n_paths))};
    };
    const std::chrono::duration<double> elapsed = Clock::now() - start;
    return {estimate(kPrice), estimate(kDelta), estimate(kGamma), estimate(kVega),
            estimate(kRho),   n_paths,          elapsed.count()};
}

// The derivatives of log density(S_T), written in terms of the Z that produced S_T. Each one
// multiplies the payoff to give that Greek (rho also needs the discount factor's -T).
struct Scores {
    double spot;
    double inv_spot_diffusion;  // 1 / (S_0 vol sqrt(T))
    double root_t;
    double inv_vol;
    double maturity;

    explicit Scores(const EuropeanOption& o)
        : spot(o.spot),
          inv_spot_diffusion(1.0 / (o.spot * o.vol * std::sqrt(o.maturity))),
          root_t(std::sqrt(o.maturity)),
          inv_vol(1.0 / o.vol),
          maturity(o.maturity) {}

    Sample weigh(double payoff, double z) const noexcept {
        const double delta = z * inv_spot_diffusion;
        const double gamma = (z * z - 1.0) * inv_spot_diffusion * inv_spot_diffusion - delta / spot;
        const double vega = (z * z - 1.0) * inv_vol - z * root_t;
        const double rho = z * root_t * inv_vol - maturity;
        return {payoff, payoff * delta, payoff * gamma, payoff * vega, payoff * rho};
    }
};

}  // namespace

GreeksResult greeks_european(const EuropeanOption& option, const McConfig& config) {
    validate_terms(option);
    validate_config(config);

    const double spot = option.spot;
    const double strike = option.strike;
    const double maturity = option.maturity;
    const double root_t = std::sqrt(maturity);
    const double diffusion = option.vol * root_t;
    const double drift = (option.rate - 0.5 * option.vol * option.vol) * maturity;
    const double sign = option.type == OptionType::Call ? 1.0 : -1.0;

    return run(config, std::exp(-option.rate * maturity), [=](auto& rng) noexcept -> Sample {
        const double z = inv_norm_cdf(rng.uniform_open());
        const double s_t = spot * std::exp(drift + diffusion * z);
        const double payoff = sign * (s_t - strike);
        if (!(payoff > 0.0)) {
            return {};
        }
        // S_T is proportional to S_0, and dS_T / dvol = S_T (sqrt(T) Z - vol T). The rate moves
        // both S_T and the discount factor; for a call or put only the strike's part is left.
        // The delta jumps at the strike, so gamma can't be found the same way: it differentiates
        // the likelihood-ratio delta, payoff * Z / (S_0 vol sqrt(T)), along the path instead.
        return {payoff, sign * s_t / spot, sign * strike * z / (spot * spot * diffusion),
                sign * s_t * (root_t * z - option.vol * maturity), sign * strike * maturity};
    });
}

GreeksResult greeks_digital(const EuropeanOption& option, const McConfig& config) {
    validate_terms(option);
    validate_config(config);

    const double root_t = std::sqrt(option.maturity);
    const double drift = (option.rate - 0.5 * option.vol * option.vol) * option.maturity;
    // S_T > strike exactly when Z is above this.
    const double z_strike =
        (std::log(option.strike / option.spot) - drift) / (option.vol * root_t);
    const bool is_call = option.type == OptionType::Call;
    const Scores scores(option);

    return run(config, std::exp(-option.rate * option.maturity),
               [=](auto& rng) noexcept -> Sample {
                   const double z = inv_norm_cdf(rng.uniform_open());
                   const bool pays = is_call ? z > z_strike : z < z_strike;
                   return pays ? scores.weigh(1.0, z) : Sample{};
               });
}

GreeksResult greeks_asian(const AsianOption& option, const McConfig& config) {
    const EuropeanOption& terms = option.terms;
    validate_terms(terms);
    validate_steps(option.n_steps);
    validate_config(config);

    const int n_steps = option.n_steps;
    const double m = static_cast<double>(n_steps);
    const double spot = terms.spot;
    const double strike = terms.strike;
    const double vol = terms.vol;
    const double maturity = terms.maturity;
    const double dt = maturity / m;
    const double root_dt = std::sqrt(dt);
    const double log_spot = std::log(spot);
    const double drift = (terms.rate - 0.5 * vol * vol) * dt;
    const double sign = terms.type == OptionType::Call ? 1.0 : -1.0;
    const bool arithmetic = option.average == Average::Arithmetic;

    return run(config, std::exp(-terms.rate * maturity), [=](auto& rng) noexcept -> Sample {
        // For the average A, accumulate A itself, dA/dvol and dA/drate. For the arithmetic
        // average these are means of S(t_i), S(t_i) (W(t_i) - vol t_i) and S(t_i) t_i; for the
        // geometric one they are the means of the logs, multiplied by G at the end.
        double log_s = log_spot;
        double w = 0.0;
        double first_z = 0.0;
        double sum = 0.0;
        double sum_vol = 0.0;
        double sum_rate = 0.0;
        for (int k = 1; k <= n_steps; ++k) {
            const double z = inv_norm_cdf(rng.uniform_open());
            if (k == 1) {
                first_z = z;
            }
            log_s += drift + vol * root_dt * z;
            w += root_dt * z;
            const double t = dt * static_cast<double>(k);
            const double weight = arithmetic ? std::exp(log_s) : 1.0;
            sum += arithmetic ? weight : log_s;
            sum_vol += weight * (w - vol * t);
            sum_rate += weight * t;
        }
        const double average = arithmetic ? sum / m : std::exp(sum / m);
        const double scale = arithmetic ? 1.0 / m : average / m;
        const double payoff = sign * (average - strike);
        if (!(payoff > 0.0)) {
            return {};
        }
        // S_0 only enters the density through the first step, so gamma's score uses that Z.
        return {payoff, sign * average / spot,
                sign * strike * first_z / (spot * spot * vol * root_dt), sign * scale * sum_vol,
                sign * scale * sum_rate - maturity * payoff};
    });
}

GreeksResult greeks_up_and_out(const UpAndOutOption& option, const McConfig& config) {
    const EuropeanOption& terms = option.terms;
    validate_terms(terms);
    validate_steps(option.n_steps);
    require(positive_finite(option.barrier), "barrier must be positive and finite");
    require(option.barrier > terms.spot, "barrier must be above spot (otherwise already knocked out)");
    validate_config(config);

    const int n_steps = option.n_steps;
    const double spot = terms.spot;
    const double strike = terms.strike;
    const double vol = terms.vol;
    const double maturity = terms.maturity;
    const double dt = maturity / static_cast<double>(n_steps);
    const double root_dt = std::sqrt(dt);
    const double log_spot = std::log(spot);
    const double log_barrier = std::log(option.barrier);
    const double drift = (terms.rate - 0.5 * vol * vol) * dt;
    const double sign = terms.type == OptionType::Call ? 1.0 : -1.0;
    const double inv_first = 1.0 / (spot * vol * root_dt);

    return run(config, std::exp(-terms.rate * maturity), [=](auto& rng) noexcept -> Sample {
        double log_s = log_spot;
        double first_z = 0.0;
        double sum_z = 0.0;
        double sum_z2 = 0.0;
        bool alive = true;
        // As in price_up_and_out, a knocked-out path still draws all of its normals.
        for (int k = 0; k < n_steps; ++k) {
            const double z = inv_norm_cdf(rng.uniform_open());
            if (k == 0) {
                first_z = z;
            }
            sum_z += z;
            sum_z2 += z * z;
            log_s += drift + vol * root_dt * z;
            alive = alive && log_s < log_barrier;
        }
        const double payoff = alive ? sign * (std::exp(log_s) - strike) : 0.0;
        if (!(payoff > 0.0)) {
            return {};
        }
        // The path's density is a product over steps. S_0 is only in the first factor; the vol
        // and the rate are in all of them, so their scores are sums.
        const double delta = first_z * inv_first;
        const double gamma = (first_z * first_z - 1.0) * inv_first * inv_first - delta / spot;
        const double vega = (sum_z2 - static_cast<double>(n_steps)) / vol - root_dt * sum_z;
        const double rho = root_dt * sum_z / vol - maturity;
        return {payoff, payoff * delta, payoff * gamma, payoff * vega, payoff * rho};
    });
}

}  // namespace mcpricer
