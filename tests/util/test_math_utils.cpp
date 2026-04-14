#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/math_utils.hpp"

#include <type_traits>
#include <vector>

using namespace fgbs;

TEST_CASE("Combinatorics helpers return expected values", "[math]") {
    REQUIRE(binomial<usize>(5, 0) == 1);
    REQUIRE(binomial<usize>(5, 1) == 5);
    REQUIRE(binomial<usize>(5, 2) == 10);
    REQUIRE(binomial<usize>(5, 3) == 10);
    REQUIRE(binomial<usize>(5, 5) == 1);
    REQUIRE(binomial<usize>(5, 6) == 0);

    REQUIRE(factorial<usize>(0) == 1);
    REQUIRE(factorial<usize>(5) == 120);

    REQUIRE(parity_factorial<usize>(1) == -1.0);
    REQUIRE(parity_factorial<usize>(2) == 2.0);
    REQUIRE(parity_factorial<usize>(3) == -6.0);
}

TEST_CASE("Bit and parity helpers return expected values", "[math]") {
    REQUIRE(parity<usize>(0) == 1.0);
    REQUIRE(parity<usize>(1) == -1.0);

    REQUIRE(pow2<usize>(0) == 1);
    REQUIRE(pow2<usize>(5) == 32);

    REQUIRE(log2<usize>(1) == 0);
    REQUIRE(log2<usize>(8) == 3);

    const auto ones = get_ones<8>(static_cast<u8>(0b10101001));
    const auto zeros = get_zeros<8>(static_cast<u8>(0b10101001));

    const std::vector<upto<8>> expected_ones{0, 3, 5, 7};
    const std::vector<upto<8>> expected_zeros{1, 2, 4, 6};
    REQUIRE(ones == expected_ones);
    REQUIRE(zeros == expected_zeros);
}

TEST_CASE("ones_to_usize converts one-indices to bitmask", "[math]") {
    std::vector<usize> ones{0, 2, 4};
    REQUIRE(ones_to_usize(ones) == 21);

    std::vector<usize> shuffled{4, 0, 2};
    REQUIRE(ones_to_usize(shuffled) == 21);
}
