#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/cumulant_utils.hpp"
#include "fgbs/core/structs.hpp"
#include "fgbs/cumulants.hpp"
#include "fgbs/layout.hpp"

#include <vector>

using namespace fgbs;

TEST_CASE("compute_cumulant_coeff_vec returns identity coefficients when input is cumulants", "[cumulant]") {
    CumulantLayout<100> layout(3);
    layout.cumulant_term_vec = {1, 2, 4};

    const auto coeff = compute_cumulant_coeff_vec(layout, 128, true);

    REQUIRE(coeff.size() == layout.cumulant_term_vec.size());
    for (const auto value : coeff) {
        REQUIRE(value == Catch::Approx(1.0));
    }
}

TEST_CASE("compute_cumulant_coeff_vec matches parity-factorial path for population cumulants", "[cumulant]") {
    CumulantLayout<100> layout(3);
    layout.cumulant_term_vec = {1, 2, 4};

    const auto coeff = compute_cumulant_coeff_vec(layout, 0, false);

    REQUIRE(coeff.size() == 3);
    REQUIRE(coeff[0] == Catch::Approx(parity_factorial<usize>(0)));
    REQUIRE(coeff[1] == Catch::Approx(parity_factorial<usize>(1)));
    REQUIRE(coeff[2] == Catch::Approx(parity_factorial<usize>(3)));
}

TEST_CASE("compute_cumulant_coeff_vec produces unit coefficient for first-order terms", "[cumulant]") {
    CumulantLayout<100> layout(1);
    layout.cumulant_term_vec = {1};
    layout.cumulant_order_vec = {1};

    const auto coeff = compute_cumulant_coeff_vec(layout, 64, false);

    REQUIRE(coeff.size() == 1);
    REQUIRE(coeff[0] == Catch::Approx(1.0));
}

TEST_CASE("generate_cumulant_layout does not encode the empty partition as a cumulant term", "[cumulant]") {
    auto cumulant_layout_result = generate_cumulant_layout<100>(1);
    REQUIRE(cumulant_layout_result.ok());

    const auto& cumulant_layout = cumulant_layout_result.value();
    REQUIRE(cumulant_layout.cumulant_term_range_vec == std::vector<usize>{0, 0, 1});
    REQUIRE(cumulant_layout.cumulant_term_vec == std::vector<usize>{1});
    REQUIRE(cumulant_layout.cumulant_order_vec == std::vector<usize>{1});

    const auto coeff = compute_cumulant_coeff_vec(cumulant_layout, 64, false);
    REQUIRE(coeff.size() == 1);
    REQUIRE(coeff[0] == Catch::Approx(1.0));
}

TEST_CASE("validate_cumulant_layout rejects zero-arity cumulant terms", "[cumulant][validation]") {
    auto bitstring_layout_result = generate_bitstring_layout<100>(1);
    REQUIRE(bitstring_layout_result.ok());

    CumulantLayout<100> invalid_layout(1);
    invalid_layout.cumulant_term_range_vec = {0, 1, 1};
    invalid_layout.cumulant_order_range_vec = {0, 0, 0};
    invalid_layout.cumulant_index_range_vec = {0, 0, 0};
    invalid_layout.cumulant_term_vec = {0};

    const auto validate_result = validate_cumulant_layout(bitstring_layout_result.value(), invalid_layout);
    REQUIRE(!validate_result.ok());
}

TEST_CASE("compute_cumulant_coeff matches expected value for a simple two-term case", "[cumulant]") {
    const usize sample_count = 5;
    const usize order_arr[] = {1, 1};

    std::vector<real> ratio_vec(3, 0.0);
    ratio_vec[1] = 1.0 / static_cast<real>(sample_count);
    ratio_vec[2] = 1.0 / static_cast<real>(sample_count * (sample_count - 1));

    std::vector<std::vector<real>> mult_vec(2, std::vector<real>(2, 0.0));
    mult_vec[0][0] = 1.0;
    mult_vec[1][1] = 1.0;

    const auto coeff = compute_cumulant_coeff(sample_count, Slice<usize>{order_arr, 2}, ratio_vec, mult_vec);

    REQUIRE(coeff == Catch::Approx(-1.25));
}

TEST_CASE("compute_cumulants rejects finite-sample correction from moment-cumulant input", "[cumulant]") {
    auto bitstring_layout_result = generate_bitstring_layout<100>(2);
    REQUIRE(bitstring_layout_result.ok());

    auto cumulant_layout_result = generate_cumulant_layout<100>(2);
    REQUIRE(cumulant_layout_result.ok());

    const auto& bitstring_layout = bitstring_layout_result.value();
    const auto& cumulant_layout = cumulant_layout_result.value();
    std::vector<real> moment_cumulant_vec(bitstring_layout.len, real{0.0});

    const auto cumulants_result = compute_cumulants<100>(bitstring_layout, cumulant_layout, moment_cumulant_vec, 8, true);

    REQUIRE(!cumulants_result.ok());
}

TEST_CASE("compute_cumulants rejects finite-sample correction when sample count is below cutoff order", "[cumulant]") {
    auto bitstring_layout_result = generate_bitstring_layout<100>(3);
    REQUIRE(bitstring_layout_result.ok());

    auto cumulant_layout_result = generate_cumulant_layout<100>(3);
    REQUIRE(cumulant_layout_result.ok());

    const auto& bitstring_layout = bitstring_layout_result.value();
    const auto& cumulant_layout = cumulant_layout_result.value();
    std::vector<real> correlator_vec(bitstring_layout.len, real{0.0});

    const auto cumulants_result = compute_cumulants<100>(bitstring_layout, cumulant_layout, correlator_vec, 2, false);

    REQUIRE(!cumulants_result.ok());
}
