#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/bitstring_utils.hpp"

#include <array>
#include <vector>

using namespace fgbs;

namespace {

template<usize N>
void run_basic_bitstring_checks() {
    Bitstring<N> bits{};

    REQUIRE(get_weight<N>(bits) == 0);

    const usize mid = N / 2;
    set_bit<N>(bits, 0);
    set_bit<N>(bits, mid);
    set_bit<N>(bits, N - 1);

    REQUIRE(get_bit<N>(bits, 0));
    REQUIRE(get_bit<N>(bits, mid));
    REQUIRE(get_bit<N>(bits, N - 1));
    REQUIRE_FALSE(get_bit<N>(bits, mid + 1));
    REQUIRE(get_weight<N>(bits) == 3);

    flip_bit<N>(bits, mid);
    REQUIRE_FALSE(get_bit<N>(bits, mid));
    REQUIRE(get_weight<N>(bits) == 2);

    Bitstring<N> parity_bits{};
    set_bit<N>(parity_bits, 0);
    set_bit<N>(parity_bits, 2);
    set_bit<N>(parity_bits, 5);

    REQUIRE(partial_parity<N>(parity_bits, 3) == 1);
    REQUIRE(partial_parity<N>(parity_bits, 6) == -1);

    Bitstring<N> other{};
    set_bit<N>(other, 2);
    set_bit<N>(other, 5);
    set_bit<N>(other, 7);

    REQUIRE(characteristic<N>(parity_bits, other) == 1);

    const auto str = to_str<N>(parity_bits);
    REQUIRE(str.size() == N);
    REQUIRE(str[0] == '1');
    REQUIRE(str[1] == '0');
    REQUIRE(str[2] == '1');

    std::array<char, N> buffer{};
    to_str<N>(parity_bits, buffer.data());
    REQUIRE(buffer[5] == '1');
    REQUIRE(buffer[6] == '0');
}

template<usize N>
void run_ones_zeros_checks() {
    Bitstring<N> bits{};
    set_bit<N>(bits, 1);
    set_bit<N>(bits, 4);
    set_bit<N>(bits, 10);

    const auto ones = get_ones<N>(bits, 12);
    const auto zeros = get_zeros<N>(bits, 12);

    const std::vector<upto<N>> expected_ones{1, 4, 10};
    REQUIRE(ones == expected_ones);
    REQUIRE(zeros.size() == 9);
    REQUIRE(zeros.front() == 0);
    REQUIRE(zeros.back() == 11);
}

}

TEST_CASE("Bitstring operations are correct for supported bitstring sizes", "[bitstring]") {
    run_basic_bitstring_checks<100>();
    run_basic_bitstring_checks<144>();
}

TEST_CASE("Bitstring one/zero extraction is correct for supported bitstring sizes", "[bitstring]") {
    run_ones_zeros_checks<100>();
    run_ones_zeros_checks<144>();
}
