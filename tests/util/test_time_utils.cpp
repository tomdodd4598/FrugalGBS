#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/time_utils.hpp"

#include <chrono>
#include <thread>

using namespace fgbs;

TEST_CASE("Time utilities provide non-negative durations", "[time]") {
    const auto start = time_now();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));

    const auto elapsed = time_since(start);
    REQUIRE(elapsed >= 0.0);

    REQUIRE(time_interval(start, start) == Catch::Approx(0.0).margin(1e-12));
}
