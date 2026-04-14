#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/type_utils.hpp"

#include <type_traits>
#include <vector>

using namespace fgbs;

static_assert(std::is_same_v<upto<100>, u8>);
static_assert(std::is_same_v<upto<300>, u16>);
static_assert(std::is_same_v<upto<70000>, u32>);
static_assert(std::is_same_v<remove_cvref_t<int const&>, int>);
static_assert(std::is_same_v<collection_value_t<std::vector<int>>, int>);

TEST_CASE("Type aliases and traits remain stable", "[types]") {
    REQUIRE(sizeof(i8) == 1);
    REQUIRE(sizeof(u16) == 2);
    REQUIRE(sizeof(f64) == 8);

    REQUIRE(std::is_class_v<std::vector<int>>);
    REQUIRE_FALSE(std::is_class_v<int>);
}
