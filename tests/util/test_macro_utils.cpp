#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/macro_utils.hpp"
#include "fgbs/core/type_utils.hpp"

#include <string>

using namespace fgbs;

TEST_CASE("Stringify macro preserves token text", "[macro]") {
    REQUIRE(std::string(FGBS_INTERNAL_STRINGIFY(FGBS_INTERNAL_TOKEN)) == "FGBS_INTERNAL_TOKEN");
}

TEST_CASE("Pointer cast macro can cast and recover pointer type", "[macro]") {
    const u32 value = 0xABCD1234u;
    auto const* bytes = FGBS_INTERNAL_PTR_CAST(const u8*, &value);
    auto const* roundtrip = FGBS_INTERNAL_PTR_CAST(const u32*, bytes);
    REQUIRE(*roundtrip == value);
}
