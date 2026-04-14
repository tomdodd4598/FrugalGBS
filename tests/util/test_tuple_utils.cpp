#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/tuple_utils.hpp"

#include <cstddef>
#include <string>
#include <tuple>
#include <vector>

using namespace fgbs;

TEST_CASE("apply_ordered visits tuple elements in declaration order", "[tuple]") {
    const auto tup = std::make_tuple(1, 2, 3);

    std::vector<int> visited;
    ::fgbs::apply_ordered([&](auto const& x) { visited.push_back(x); }, tup);

    const std::vector<int> expected_visited{1, 2, 3};
    REQUIRE(visited == expected_visited);
}

TEST_CASE("apply_ordered works with heterogeneous tuples", "[tuple]") {
    const auto tup = std::make_tuple(std::string("a"), std::string("bc"), std::string("def"));

    std::size_t total_size = 0;
    ::fgbs::apply_ordered([&](auto const& x) { total_size += x.size(); }, tup);

    REQUIRE(total_size == 6);
}
