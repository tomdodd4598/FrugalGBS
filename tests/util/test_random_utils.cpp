#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/random_utils.hpp"

#include <cmath>
#include <vector>

using namespace fgbs;

TEST_CASE("Random utility generators produce values within configured bounds", "[random]") {
    const uint seed = 4598u;

    UniformRandomInt<int> int_rand(seed, 10, 20);
    for (usize i = 0; i < 128; ++i) {
        const auto value = int_rand();
        REQUIRE(value >= 10);
        REQUIRE(value <= 20);
    }

    UniformRandomReal<real> real_rand(seed + 1, real{0.0}, real{1.0});
    for (usize i = 0; i < 128; ++i) {
        const auto value = real_rand();
        REQUIRE(value >= real{0.0});
        REQUIRE(value <= real{1.0});
    }

    NormalRandomReal<real> normal_rand(seed + 2, real{0.0}, real{1.0});
    for (usize i = 0; i < 64; ++i) {
        REQUIRE(std::isfinite(static_cast<double>(normal_rand())));
    }

    const auto samples = get_random_vector<real>(real_rand, 32);
    REQUIRE(samples.size() == 32);
}
