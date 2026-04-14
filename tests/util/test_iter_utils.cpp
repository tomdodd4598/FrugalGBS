#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/iter_utils.hpp"

#include <algorithm>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace fgbs;

namespace {

template<typename PARTITION>
std::string normalize_partition(PARTITION const& partition) {
    std::vector<std::vector<int>> blocks;
    for (auto const& block : partition) {
        std::vector<int> normalized_block(block.begin(), block.end());
        std::sort(normalized_block.begin(), normalized_block.end());
        blocks.push_back(std::move(normalized_block));
    }

    std::sort(blocks.begin(), blocks.end());

    std::stringstream ss;
    for (auto const& block : blocks) {
        ss << "[";
        for (usize i = 0; i < block.size(); ++i) {
            if (i > 0) {
                ss << ",";
            }
            ss << block[i];
        }
        ss << "]";
    }
    return ss.str();
}

}

TEST_CASE("map transforms iterable elements", "[iter]") {
    const std::vector<int> values{1, 2, 3, 4};

    const auto squares = map(values, [](int x) { return x * x; });
    const std::vector<int> expected_squares{1, 4, 9, 16};
    REQUIRE(squares == expected_squares);

    const auto doubled = map(values.begin(), values.end(), [](int x) { return 2 * x; });
    const std::vector<int> expected_doubled{2, 4, 6, 8};
    REQUIRE(doubled == expected_doubled);
}

TEST_CASE("for_each_combination emits expected combinations", "[iter]") {
    const std::vector<int> values{1, 2, 3, 4};
    std::vector<std::vector<int>> combos;

    for_each_combination(values.cbegin(), values.cend(), 2, [&](auto&& combo) { combos.push_back(std::move(combo)); });

    REQUIRE(combos == std::vector<std::vector<int>>{{1, 2}, {1, 3}, {1, 4}, {2, 3}, {2, 4}, {3, 4}});

    std::vector<std::vector<int>> full;
    for_each_combination(values.cbegin(), values.cend(), values.size(), [&](auto&& combo) { full.push_back(std::move(combo)); });
    const std::vector<std::vector<int>> expected_full{{1, 2, 3, 4}};
    REQUIRE(full == expected_full);

    std::vector<std::vector<int>> none;
    for_each_combination(values.cbegin(), values.cend(), values.size() + 1, [&](auto&& combo) { none.push_back(std::move(combo)); });
    REQUIRE(none.empty());
}

TEST_CASE("for_each_partition enumerates constrained set partitions", "[iter]") {
    const std::vector<int> values{0, 1, 2};

    std::set<std::string> unrestricted;
    for_each_partition(values.cbegin(), values.cend(), 0, [&](auto&& partition) { unrestricted.insert(normalize_partition(partition)); });

    REQUIRE(unrestricted.size() == 5);
    REQUIRE(unrestricted.count("[0][1][2]") == 1);
    REQUIRE(unrestricted.count("[0][1,2]") == 1);
    REQUIRE(unrestricted.count("[0,2][1]") == 1);
    REQUIRE(unrestricted.count("[0,1][2]") == 1);
    REQUIRE(unrestricted.count("[0,1,2]") == 1);

    std::set<std::string> limit_one;
    for_each_partition(values.cbegin(), values.cend(), 1, [&](auto&& partition) { limit_one.insert(normalize_partition(partition)); });

    const std::set<std::string> expected_limit_one{"[0][1][2]"};
    REQUIRE(limit_one == expected_limit_one);
}
