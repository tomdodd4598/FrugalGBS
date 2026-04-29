#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/stat_utils.hpp"

#include <numeric>
#include <vector>

using namespace fgbs;

TEST_CASE("Mean and variance helpers match expected values", "[stats]") {
    const std::vector<f64> xs{1.0, 2.0, 3.0, 4.0};

    REQUIRE(compute_mean(xs) == Catch::Approx(2.5));
    REQUIRE(compute_variance(xs) == Catch::Approx(1.25));

    REQUIRE(compute_mean(std::vector<f64>{}) == Catch::Approx(0.0));
    REQUIRE(compute_variance(std::vector<f64>{1.0}) == Catch::Approx(0.0));
}

TEST_CASE("compute_sums supports generic template instantiations", "[stats]") {
    const std::vector<std::vector<int>> values{{1, 2, 3}, {5, 7, 11}};
    const auto sums = compute_sums<f64, int>(values, 2.0);

    const std::vector<f64> expected{3.0, 4.5, 7.0};
    REQUIRE(sums == expected);
}

TEST_CASE("Resampling preserves paired data alignment", "[stats]") {
    std::vector<int> xs(20);
    std::iota(xs.begin(), xs.end(), 0);

    std::vector<int> ys;
    ys.reserve(xs.size());
    for (auto x : xs) {
        ys.push_back(100 + x);
    }

    const auto [xs_resampled, ys_resampled] = resample(xs, ys, 2026);

    REQUIRE(xs_resampled.size() == xs.size());
    REQUIRE(ys_resampled.size() == ys.size());

    for (usize i = 0; i < xs_resampled.size(); ++i) {
        REQUIRE(ys_resampled[i] - xs_resampled[i] == 100);
    }
}

TEST_CASE("Linear regression stats are correct for perfect linear data", "[stats]") {
    std::vector<f64> xs(20);
    std::iota(xs.begin(), xs.end(), 0.0);

    std::vector<f64> ys;
    ys.reserve(xs.size());
    for (const auto x : xs) {
        ys.push_back(2.0 * x + 1.0);
    }

    const auto [corr, grad, intercept] = compute_linear_regression_stats(xs, ys);
    REQUIRE(corr == Catch::Approx(1.0).epsilon(1e-12));
    REQUIRE(grad == Catch::Approx(2.0).epsilon(1e-12));
    REQUIRE(intercept == Catch::Approx(1.0).epsilon(1e-12));
}

TEST_CASE("Ranking handles ties using averaged ranks", "[stats]") {
    const std::vector<int> values{10, 20, 20, 40};
    const auto ranks = compute_ranks(values);

    const std::vector<f64> expected_ranks{1.0, 2.5, 2.5, 4.0};
    REQUIRE(ranks == expected_ranks);
}

TEST_CASE("Pearson and Spearman regression info are computed consistently", "[stats]") {
    std::vector<f64> xs(20);
    std::iota(xs.begin(), xs.end(), 1.0);

    std::vector<f64> linear_ys;
    linear_ys.reserve(xs.size());
    for (const auto x : xs) {
        linear_ys.push_back(3.0 * x - 2.0);
    }

    const auto pearson = compute_pearson_regression_info(xs, linear_ys, 32, 4598u);
    REQUIRE(pearson.correlation == Catch::Approx(1.0).epsilon(1e-10));
    REQUIRE(pearson.gradient == Catch::Approx(3.0).epsilon(1e-10));
    REQUIRE(pearson.intercept == Catch::Approx(-2.0).epsilon(1e-10));
    REQUIRE(pearson.correlation_error >= 0.0);
    REQUIRE(pearson.gradient_error >= 0.0);
    REQUIRE(pearson.intercept_error >= 0.0);

    std::vector<f64> monotonic_ys;
    monotonic_ys.reserve(xs.size());
    for (const auto x : xs) {
        monotonic_ys.push_back(x * x);
    }

    const auto spearman = compute_spearman_regression_info(xs, monotonic_ys, 32, 4598u);
    REQUIRE(spearman.correlation == Catch::Approx(1.0).epsilon(1e-10));
    REQUIRE(spearman.gradient == Catch::Approx(1.0).epsilon(1e-10));
    REQUIRE(spearman.intercept == Catch::Approx(0.0).epsilon(1e-10));
}
