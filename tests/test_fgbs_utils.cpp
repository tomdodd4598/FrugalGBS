#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/cumulant_utils.hpp"
#include "fgbs/core/cov_matrix_io.hpp"
#include "fgbs/core/fgbs_validation.hpp"
#include "fgbs/core/index_utils.hpp"
#include "fgbs/core/matrix_utils.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>

using namespace fgbs;

namespace {

std::filesystem::path make_temp_path(char const* stem) {
    const auto unique = std::to_string(static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count()));
    return std::filesystem::temp_directory_path() / build_string(stem, "_", unique, ".csv");
}

}

TEST_CASE("to_moment_cumulant follows expected mapping", "[fgbs][utils]") {
    constexpr real c = 0.8;
    REQUIRE(to_moment_cumulant(c, 1) == Catch::Approx(0.5 - 0.5 * c));
    REQUIRE(to_moment_cumulant(c, 2) == Catch::Approx(0.25 * c));
    REQUIRE(to_moment_cumulant(c, 3) == Catch::Approx(-0.125 * c));
}

TEST_CASE("ones_index maps one locations using gbs index arrays", "[fgbs][utils]") {
    const std::vector<usize> ones{2, 5};
    const auto index = ones_index<100>(ones, 2);

    const auto expected = gbs_index_arrays<100>[2][5] + gbs_index_arrays<100>[1][2];
    REQUIRE(index == expected);
}

TEST_CASE("reverse_cov_matrix swaps top/bottom mode ordering", "[fgbs][utils]") {
    Matrix<f64> cov(4, 4);
    for (usize i = 0; i < 4; ++i) {
        for (usize j = 0; j < 4; ++j) {
            cov(i, j) = static_cast<f64>(10 * i + j);
        }
    }

    reverse_cov_matrix(cov);

    const std::array<usize, 4> perm{1, 0, 3, 2};
    for (usize i = 0; i < 4; ++i) {
        for (usize j = 0; j < 4; ++j) {
            REQUIRE(cov(i, j) == Catch::Approx(static_cast<f64>(10 * perm[i] + perm[j])));
        }
    }
}

TEST_CASE("get_cov_matrix reads csv matrices", "[fgbs][utils]") {
    const auto path = make_temp_path("fgbs_cov_matrix");

    {
        std::ofstream out(path);
        out << "1.0,2.0\n";
        out << "3.5,4.5\n";
    }

    auto cov_matrix_result = get_cov_matrix(path.string());
    REQUIRE(cov_matrix_result.ok());
    auto const& cov = cov_matrix_result.value();
    REQUIRE(cov.rows() == 2);
    REQUIRE(cov.cols() == 2);
    REQUIRE(cov(0, 0) == Catch::Approx(1.0));
    REQUIRE(cov(0, 1) == Catch::Approx(2.0));
    REQUIRE(cov(1, 0) == Catch::Approx(3.5));
    REQUIRE(cov(1, 1) == Catch::Approx(4.5));

    std::filesystem::remove(path);
}

TEST_CASE("get_cov_matrix rejects non-square csv matrices", "[fgbs][utils]") {
    const auto path = make_temp_path("fgbs_cov_matrix_non_square");

    {
        std::ofstream out(path);
        out << "1.0,2.0\n";
        out << "3.0\n";
    }

    auto cov_matrix_result = get_cov_matrix(path.string());
    REQUIRE(!cov_matrix_result.ok());

    std::filesystem::remove(path);
}

TEST_CASE("get_cov_matrix rejects non-numeric csv values", "[fgbs][utils]") {
    const auto path = make_temp_path("fgbs_cov_matrix_bad_value");

    {
        std::ofstream out(path);
        out << "1.0,foo\n";
        out << "3.0,4.0\n";
    }

    auto cov_matrix_result = get_cov_matrix(path.string());
    REQUIRE(!cov_matrix_result.ok());

    std::filesystem::remove(path);
}

TEST_CASE("validate_cov_matrix rejects symmetric matrices with non-positive-definite cov + I", "[fgbs][utils]") {
    Matrix<f64> cov(2, 2);
    cov << -2.5, 0.0,
            0.0, -2.5;

    const auto validate_result = validate_cov_matrix(cov, 1);
    REQUIRE(!validate_result.ok());
}
