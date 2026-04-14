#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/stat_structs.hpp"

using namespace fgbs;

TEST_CASE("LinregressInfo stores regression and error values", "[stats][structs]") {
    const LinregressInfo info{0.9, 0.01, 1.5, 0.02, -0.3, 0.05};

    REQUIRE(info.correlation == Catch::Approx(0.9));
    REQUIRE(info.correlation_error == Catch::Approx(0.01));
    REQUIRE(info.gradient == Catch::Approx(1.5));
    REQUIRE(info.gradient_error == Catch::Approx(0.02));
    REQUIRE(info.intercept == Catch::Approx(-0.3));
    REQUIRE(info.intercept_error == Catch::Approx(0.05));
}
