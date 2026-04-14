#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/io_utils.hpp"

#include <limits>
#include <sstream>
#include <string>

using namespace fgbs;

TEST_CASE("set_real_precision configures stream precision for real values", "[io]") {
    std::stringstream ss;
    set_real_precision(ss);

    const real value = real{1.0} / real{7.0};
    ss << value;

    const auto text = ss.str();
    REQUIRE(text.size() >= std::numeric_limits<real>::digits10 - 2);

    const auto parsed = std::stod(text);
    REQUIRE(parsed == Catch::Approx(static_cast<double>(value)).epsilon(1e-5));
}
