#include "fgbs/core/stat_utils.hpp"

namespace fgbs {

template<typename T, typename V>
std::vector<T> compute_sums(std::vector<std::vector<V>> const& vecs, T sum_divisor) {
    const auto vec_count = vecs.size();
    if (vec_count == 0) {
        return std::vector<T>{};
    }

    const auto result_count = vecs[0].size();
    std::vector<T> sums(result_count);

    #pragma omp parallel for default(none) shared(sums, vecs, sum_divisor) firstprivate(result_count, vec_count)
    for (usize i = 0; i < result_count; ++i) {
        V total_sum = 0;
        for (usize j = 0; j < vec_count; ++j) {
            total_sum += vecs[j][i];
        }

        sums[i] = static_cast<T>(total_sum) / sum_divisor;
    }

    return sums;
}

template std::vector<real> compute_sums<real, i64>(std::vector<std::vector<i64>> const& vecs, real sum_divisor);

}
