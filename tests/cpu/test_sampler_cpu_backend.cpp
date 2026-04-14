#include <catch2/catch_test_macros.hpp>

#include "fgbs/cpu/cpu_sampler.hpp"

using namespace fgbs;

TEST_CASE("CPU sampler marginal-size helpers match closed-form formulas", "[sampler][cpu]") {
    REQUIRE(cpu::partial_marginal_arr_size<100>() == 100 * 99 / 2);
    REQUIRE(cpu::elided_marginal_arr_size<100>() == 100 * 99 / 2);
    REQUIRE(cpu::partial_elided_marginal_arr_size<100>() == 100 * 99 * 98 / 6);
    REQUIRE(cpu::double_elided_marginal_arr_size<100>() == 100 * 99 * 98 / 6);
}

TEST_CASE("CPU probability clamping bounds scalar probabilities", "[sampler][cpu]") {
    REQUIRE(cpu::clamped_prob(real{-0.5}) == real{0.0});
    REQUIRE(cpu::clamped_prob(real{0.25}) == real{0.25});
    REQUIRE(cpu::clamped_prob(real{2.0}) == real{1.0});
}
