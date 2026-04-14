#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/fgbs_consts.hpp"
#include "fgbs/core/math_utils.hpp"

using namespace fgbs;

namespace {

template<usize N>
void check_index_array_recurrence() {
    auto const& arr = gbs_index_arrays<N>;

    for (usize i = 0; i <= 8; ++i) {
        REQUIRE(arr[0][i] == 1);

        for (usize j = 1; j <= 8; ++j) {
            const auto expected = arr[j - 1][i] + ::fgbs::binomial<usize>(i, j);
            REQUIRE(arr[j][i] == expected);
        }
    }
}

}

TEST_CASE("Constants and index arrays are consistent", "[fgbs][consts]") {
    REQUIRE(INVALID_INDEX == static_cast<usize>(-1));

    check_index_array_recurrence<100>();
    check_index_array_recurrence<144>();
}
