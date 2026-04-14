#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fgbs/fgbs_data.hpp"
#include "fgbs/fgbs_sampler.hpp"
#include "fgbs/fgbs_stats.hpp"
#if FGBS_GPU_ENABLED
#include "fgbs/gpu/gpu_utils.cuh"
#endif

#include <vector>

using namespace fgbs;

TEST_CASE("Vacuum end-to-end test yields zero samples and zero-click stats", "[e2e][vacuum]") {
    #if FGBS_GPU_ENABLED
    const auto device_init_result = gpu::set_default_device_ids();
    if (!device_init_result.ok()) {
        REQUIRE(gpu::get_device_ids().size() == 0);
        SKIP("No GPU available in runtime environment.");
    }
    #endif

    #if FGBS_GPU_ENABLED
    if (gpu::get_device_ids().size() == 0) {
        SKIP("Can not run end-to-end test without GPU, skipping...");
    }
    #endif

    constexpr usize N = 100;
    constexpr usize CUTOFF_ORDER = 1;
    constexpr usize SAMPLE_COUNT = 32;

    const auto cov = identity_matrix<f64>(2 * N);
    auto bitstring_layout_result = generate_bitstring_layout<N>(CUTOFF_ORDER);
    REQUIRE(bitstring_layout_result.ok());
    auto bitstring_layout = std::move(bitstring_layout_result.value());

    auto cumulant_layout_result = generate_cumulant_layout<N>(CUTOFF_ORDER);
    REQUIRE(cumulant_layout_result.ok());
    auto cumulant_layout = std::move(cumulant_layout_result.value());

    auto sampling_target_result = generate_sampling_target<N>(bitstring_layout, cumulant_layout, cov);
    REQUIRE(sampling_target_result.ok());
    auto sampling_target = std::move(sampling_target_result.value());

    const auto samples_result = generate_samples<N>(bitstring_layout, sampling_target, SAMPLE_COUNT, 4598u);
    REQUIRE(samples_result.ok());
    auto const& samples = samples_result.value();
    REQUIRE(samples.size() == SAMPLE_COUNT);

    const Bitstring<N> zero_bitstring{};
    for (auto const& sample : samples) {
        REQUIRE(sample == zero_bitstring);
    }

    auto click_stats = compute_sample_click_stats<N>(samples);

    REQUIRE(click_stats.total_click_probs[0] == Catch::Approx(1.0));
    REQUIRE(click_stats.total_click_prob_errors[0] == Catch::Approx(0.0));

    for (usize i = 1; i <= N; ++i) {
        REQUIRE(click_stats.total_click_probs[i] == Catch::Approx(0.0));
        REQUIRE(click_stats.total_click_prob_errors[i] == Catch::Approx(0.0));
    }
}
