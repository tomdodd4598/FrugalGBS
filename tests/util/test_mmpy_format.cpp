#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/mmpy_format.hpp"

#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace fgbs;

TEST_CASE("mm_format and py_format handle scalar types", "[mmpy]") {
    REQUIRE(mm_format(42) == "42");
    REQUIRE(py_format(42) == "42");

    REQUIRE(mm_format(true) == "True");
    REQUIRE(py_format(false) == "False");

    REQUIRE(mm_format(std::string("line\nnext")) == "\"line\\nnext\"");
    REQUIRE(py_format(std::string("line\nnext")) == "'line\\nnext'");
}

TEST_CASE("mm_format and py_format handle common containers", "[mmpy]") {
    const std::vector<int> vec{1, 2, 3};
    const std::vector<int> singleton{7};
    const std::set<int> ordered_set{1, 3};
    const std::set<int> empty_set{};
    const std::map<int, int> map_data{{1, 2}, {3, 4}};

    REQUIRE(mm_format(vec) == "{1,2,3}");
    REQUIRE(py_format(vec) == "(1, 2, 3)");
    REQUIRE(py_format(singleton) == "(7,)");

    REQUIRE(mm_format(ordered_set) == "{1,3}");
    REQUIRE(py_format(empty_set) == "set()");

    REQUIRE(mm_format(map_data) == "<|1->2,3->4|>");
    REQUIRE(py_format(map_data) == "{1: 2, 3: 4}");
}

TEST_CASE("Tuple and pointer overloads are formatted correctly", "[mmpy]") {
    REQUIRE(py_format(std::make_tuple(5)) == "(5,)");
    REQUIRE(mm_format(std::make_tuple(1, 2)) == "{1,2}");

    std::string value = "payload";
    REQUIRE(mm_format(&value) == "payload");
    REQUIRE(py_format(&value) == "payload");

    std::string* null_value = nullptr;
    REQUIRE(mm_format(null_value) == "null");
    REQUIRE(py_format(null_value) == "null");
}
