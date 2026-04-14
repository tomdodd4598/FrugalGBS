#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/matrix_utils.hpp"

using namespace fgbs;

TEST_CASE("Matrix utilities basic operations", "[matrix]") {
    const auto ident = identity_matrix<f64>(5);
    REQUIRE(ident.rows() == 5);
    REQUIRE(ident.cols() == 5);

    for (usize i = 0; i < 5; ++i) {
        for (usize j = 0; j < 5; ++j) {
            const auto expected = (i == j) ? 1.0 : 0.0;
            REQUIRE(ident(i, j) == Catch::Approx(expected));
        }
    }

    Matrix<f64> lower(3, 3);
    lower << 2.0, 0.0, 0.0, -1.0, 3.0, 0.0, 4.0, 5.0, 4.0;
    REQUIRE(triangular_determinant(lower) == Catch::Approx(24.0));
}

TEST_CASE("triangular_determinant agrees with LLT determinant relation", "[matrix]") {
    Matrix<f64> mat(3, 3);
    mat << 4.0, 0.2, 0.1, 0.2, 3.0, 0.3, 0.1, 0.3, 2.5;

    const Matrix<f64> lower = mat.llt().matrixL();
    const auto lower_det = triangular_determinant(lower);
    const auto expected = std::sqrt(mat.determinant());

    REQUIRE(lower_det == Catch::Approx(expected).epsilon(1e-12));
}
