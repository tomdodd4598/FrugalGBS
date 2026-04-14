#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/fgbs_structs.hpp"
#include "fgbs/core/bitstring_utils.hpp"

using namespace fgbs;

TEST_CASE("SublistLayout generic slicing helpers expose consistent views", "[fgbs][structs]") {
    SublistLayout<100> layout(2);
    StatsTarget<100> data;

    REQUIRE(layout.cutoff_order == 2);

    layout.sublist_size_vec = {1, 2, 1};
    layout.sublist_offset_vec = {0, 1, 3, 4};

    layout.layout_bitstring_sublists.resize(4);
    layout.ones_sublists.resize(layout.cutoff_order * 4);
    data.moment_cumulant_sublists = {0.1, 0.2, 0.3, 0.4};

    auto order1_sublist_mut = layout.get_sublist_mut(layout.layout_bitstring_sublists, 1);
    REQUIRE(order1_sublist_mut.size() == 2);

    Bitstring<100> bits{};
    ::fgbs::set_bit<100>(bits, 11);
    order1_sublist_mut[0] = bits;

    const auto order1_sublist = layout.get_sublist(layout.layout_bitstring_sublists, 1);
    REQUIRE(::fgbs::get_bit<100>(order1_sublist[0], 11));

    auto* ones_sublist_mut = layout.get_ones_sublist_ptr_mut(2, 0);
    ones_sublist_mut[0] = static_cast<upto<100>>(5);
    ones_sublist_mut[1] = static_cast<upto<100>>(8);

    auto const* ones_sublist = layout.get_ones_sublist_ptr(2, 0);
    REQUIRE(ones_sublist[0] == 5);
    REQUIRE(ones_sublist[1] == 8);

    const auto moment_sublist = layout.get_sublist(data.moment_cumulant_sublists, 1);
    REQUIRE(moment_sublist.size() == 2);
    REQUIRE(moment_sublist[0] == Catch::Approx(0.2));
    REQUIRE(moment_sublist[1] == Catch::Approx(0.3));
}
