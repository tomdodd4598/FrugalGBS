#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/slice.hpp"

#include <array>

using namespace fgbs;

TEST_CASE("Slice and SliceMut provide lightweight span-like access", "[slice]") {
    std::array<int, 4> values{1, 2, 3, 4};

    Slice<int> view(values.data(), values.size());
    REQUIRE(view.size() == 4);
    REQUIRE(view[0] == 1);
    REQUIRE(view[3] == 4);

    SliceMut<int> mutable_view(values.data(), values.size());
    REQUIRE(mutable_view.data() == values.data());
    mutable_view[1] = 20;
    mutable_view[2] = 30;

    REQUIRE(values[1] == 20);
    REQUIRE(values[2] == 30);
}
