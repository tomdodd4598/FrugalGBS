#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/random_simd.hpp"

#include <cmath>

using namespace fgbs;

TEST_CASE("SIMD random generators produce values in expected ranges", "[random][simd]") {
    constexpr uint seed = 4598u;

    UniformRandomIntSimd<int> int_rand(seed, 2, 5);
    const auto int_batch = int_rand();

    for (usize i = 0; i < static_cast<usize>(decltype(int_batch)::size); ++i) {
        const auto value = int_batch.get(i);
        REQUIRE(value >= 2);
        REQUIRE(value <= 5);
    }

    UniformRandomRealSimd<real> real_rand(seed + 1, real{0.0}, real{1.0});
    const auto real_batch = real_rand();

    for (usize i = 0; i < static_cast<usize>(decltype(real_batch)::size); ++i) {
        const auto value = real_batch.get(i);
        REQUIRE(value >= real{0.0});
        REQUIRE(value <= real{1.0});
    }

    NormalRandomRealSimd<real> normal_rand(seed + 2, real{0.0}, real{1.0});
    const auto normal_batch = normal_rand();

    for (usize i = 0; i < static_cast<usize>(decltype(normal_batch)::size); ++i) {
        REQUIRE(std::isfinite(static_cast<double>(normal_batch.get(i))));
    }
}
