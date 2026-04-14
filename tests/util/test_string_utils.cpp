#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/string_utils.hpp"

#include <vector>

using namespace fgbs;

TEST_CASE("String conversion and construction helpers", "[string]") {
    std::string value = "abc";

    REQUIRE(to_str("xyz") == "xyz");
    REQUIRE(to_str(value) == "abc");
    REQUIRE(to_str(std::string("moved")) == "moved");

    const auto integral_real = build_string("x=", real{2.0});
    REQUIRE((integral_real == "x=2" || integral_real == "x=2.0"));

    const auto mixed = build_string("a", 1, "-", real{2.5});
    REQUIRE(mixed.find("a1-") == 0);
    REQUIRE(mixed.find("2.5") != std::string::npos);
}

TEST_CASE("Parsing and formatting helpers", "[string]") {
    REQUIRE(str_to_usize("42") == 42);
    REQUIRE(str_to_real("3.5") == Catch::Approx(3.5));

    const std::vector<int> values{1, 2, 3};
    const auto joined = join_string(values.begin(), values.end(), "[", "]", ", ");
    REQUIRE(joined == "[1, 2, 3]");

    const std::vector<std::string> expected_split{"a", "", "b", ""};
    REQUIRE(split(std::string("a,,b,"), ',') == expected_split);

    REQUIRE(lowercase("HeLLo") == "hello");
    REQUIRE(pluralize("sample", 1) == "sample");
    REQUIRE(pluralize("sample", 2) == "samples");
}
