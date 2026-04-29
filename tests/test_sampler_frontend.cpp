#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fgbs.hpp"
#include "fgbs/cpu/cpu_stats.hpp"
#if FGBS_GPU_ENABLED
#include "fgbs/gpu/gpu_utils.cuh"
#endif

#include <algorithm>
#include <utility>
#include <vector>

using namespace fgbs;

namespace {

Result<std::pair<BitstringLayout<100>, SamplingTarget<100>>> make_minimal_target_data() {
    auto bitstring_layout_result = generate_bitstring_layout<100>(1);
    if (!bitstring_layout_result.ok()) {
        return Err{bitstring_layout_result.error()};
    }
    auto bitstring_layout = std::move(bitstring_layout_result.value());

    SamplingTarget<100> data;
    data.correlator_cumulant_vec.assign(bitstring_layout.len, real{0.0});
    data.first_correlator_cumulant_vec.assign(100, real{1.0});
    return Ok<std::pair<BitstringLayout<100>, SamplingTarget<100>>>{std::pair{std::move(bitstring_layout), std::move(data)}};
}

}

TEST_CASE("Sampler reports initialization errors for invalid input", "[sampler]") {
    #if FGBS_GPU_ENABLED
    const auto default_ids_result = gpu::set_default_device_ids();
    if (!default_ids_result.ok()) {
        REQUIRE(gpu::get_device_ids().size() == 0);
    }
    else {
        REQUIRE(gpu::get_device_ids().size() > 0);
    }
    #endif

    BitstringLayout<100> invalid_layout(0);
    SamplingTarget<100> invalid_target;
    const auto validate_result = validate_sampling_target<100>(invalid_layout, invalid_target);
    REQUIRE(!validate_result.ok());

    const auto samples_result = generate_samples<100>(invalid_layout, invalid_target, 8, 4598u);
    REQUIRE(!samples_result.ok());
}

TEST_CASE("Sampler generation works with minimal valid in-memory data", "[sampler]") {
    #if FGBS_GPU_ENABLED
    const auto default_ids_result = gpu::set_default_device_ids();
    if (!default_ids_result.ok()) {
        REQUIRE(gpu::get_device_ids().size() == 0);
    }
    else {
        REQUIRE(gpu::get_device_ids().size() > 0);
    }
    #endif

    auto target_data_result = make_minimal_target_data();
    REQUIRE(target_data_result.ok());
    auto target_data = std::move(target_data_result.value());
    auto validate_result = validate_sampling_target<100>(target_data.first, target_data.second);
    REQUIRE(validate_result.ok());

    auto empty_samples_result = generate_samples<100>(target_data.first, target_data.second, 0, 4598u);
    REQUIRE(empty_samples_result.ok());
    REQUIRE(empty_samples_result.value().empty());

    const auto samples_result = generate_samples<100>(target_data.first, target_data.second, 16, 4598u);

    #if FGBS_GPU_ENABLED
    if (gpu::get_device_ids().size() == 0) {
        REQUIRE(!samples_result.ok());
        return;
    }
    #endif

    REQUIRE(samples_result.ok());

    auto const& samples = samples_result.value();
    REQUIRE(samples.size() == 16);

    const Bitstring<100> zero_bitstring{};
    for (auto const& sample : samples) {
        REQUIRE(sample == zero_bitstring);
    }
}

TEST_CASE("Statistics target validation rejects invalid sublist buffer length", "[stats][validation]") {
    auto bitstring_layout_result = generate_bitstring_layout<100>(1);
    REQUIRE(bitstring_layout_result.ok());

    auto const& bitstring_layout = bitstring_layout_result.value();
    auto sublist_layout_result = generate_sublist_layout<100>(bitstring_layout, 1);
    REQUIRE(sublist_layout_result.ok());

    StatsTarget<100> invalid_target;
    invalid_target.moment_cumulant_sublists.assign(1, real{0.0});

    const auto validate_result = validate_stats_target(sublist_layout_result.value(), invalid_target);
    REQUIRE(!validate_result.ok());
}

TEST_CASE("Sampler backend dispatch matches compile-time CUDA mode", "[sampler][backend]") {
    #if FGBS_GPU_ENABLED
    const auto default_ids_result = gpu::set_default_device_ids();
    if (!default_ids_result.ok()) {
        REQUIRE(gpu::get_device_ids().size() == 0);
    }
    else {
        REQUIRE(gpu::get_device_ids().size() > 0);
    }
    #endif

    auto target_data_result = make_minimal_target_data();
    REQUIRE(target_data_result.ok());
    auto target_data = std::move(target_data_result.value());
    const auto samples_result = generate_samples<100>(target_data.first, target_data.second, 4, 4598u);

    #if FGBS_GPU_ENABLED
    if (gpu::get_device_ids().size() > 0) {
        REQUIRE(samples_result.ok());
        REQUIRE(samples_result.value().size() == 4);
    }
    else {
        REQUIRE(!samples_result.ok());
    }
    #else
    REQUIRE(samples_result.ok());
    REQUIRE(samples_result.value().size() == 4);
    #endif
}

TEST_CASE("Correlator estimation returns all order sublists", "[stats]") {
    #if FGBS_GPU_ENABLED
    const auto default_ids_result = gpu::set_default_device_ids();
    if (!default_ids_result.ok()) {
        REQUIRE(gpu::get_device_ids().size() == 0);
    }
    else {
        REQUIRE(gpu::get_device_ids().size() > 0);
    }
    #endif

    auto bitstring_layout_result = generate_bitstring_layout<100>(1);
    REQUIRE(bitstring_layout_result.ok());
    auto bitstring_layout = std::move(bitstring_layout_result.value());

    auto sublist_layout_result = generate_sublist_layout<100>(bitstring_layout, 1);
    REQUIRE(sublist_layout_result.ok());
    auto sublist_layout = std::move(sublist_layout_result.value());

    std::vector<Bitstring<100>> samples(1);
    auto sample_correlator_sublists_result = estimate_sample_correlator_sublists<100>(sublist_layout, samples);

    #if FGBS_GPU_ENABLED
    if (gpu::get_device_ids().size() == 0) {
        REQUIRE(!sample_correlator_sublists_result.ok());
        return;
    }
    #endif

    REQUIRE(sample_correlator_sublists_result.ok());
    auto const& sample_correlator_sublists = sample_correlator_sublists_result.value();
    REQUIRE(sample_correlator_sublists.size() == sublist_layout.sublist_offset_vec[2]);
    REQUIRE(sublist_layout.get_sublist(sample_correlator_sublists, 0).size() == sublist_layout.sublist_size_vec[0]);
    REQUIRE(sublist_layout.get_sublist(sample_correlator_sublists, 1).size() == sublist_layout.sublist_size_vec[1]);
    REQUIRE(sublist_layout.get_sublist(sample_correlator_sublists, 0)[0] == Catch::Approx(1.0));
    REQUIRE(sublist_layout.get_sublist(sample_correlator_sublists, 1)[0] == Catch::Approx(1.0));
}

TEST_CASE("Sublist layout only strides the highest order", "[stats][layout]") {
    auto bitstring_layout_result = generate_bitstring_layout<100>(2);
    REQUIRE(bitstring_layout_result.ok());

    auto const& bitstring_layout = bitstring_layout_result.value();
    auto sublist_layout_result = generate_sublist_layout<100>(bitstring_layout, 3);
    REQUIRE(sublist_layout_result.ok());

    auto const& sublist_layout = sublist_layout_result.value();
    REQUIRE(sublist_layout.sublist_size_vec[0] == 1);
    const auto full_order1_count = static_cast<usize>(std::count(bitstring_layout.order_vec.cbegin(), bitstring_layout.order_vec.cend(), upto<100>{1}));
    REQUIRE(sublist_layout.sublist_size_vec[1] == full_order1_count);

    const auto full_order2_count = static_cast<usize>(std::count(bitstring_layout.order_vec.cbegin(), bitstring_layout.order_vec.cend(), upto<100>{2}));
    REQUIRE(sublist_layout.sublist_size_vec[2] == (full_order2_count + 2) / 3);
}

TEST_CASE("Sublist layout preserves deterministic index assignment under striding", "[stats][layout]") {
    auto bitstring_layout_result = generate_bitstring_layout<100>(2);
    REQUIRE(bitstring_layout_result.ok());

    auto const& bitstring_layout = bitstring_layout_result.value();
    auto sublist_layout_result = generate_sublist_layout<100>(bitstring_layout, 3);
    REQUIRE(sublist_layout_result.ok());

    auto const& sublist_layout = sublist_layout_result.value();
    std::vector<usize> order_visit_counts(sublist_layout.cutoff_order + 1, 0);

    for (usize i = 0; i < bitstring_layout.len; ++i) {
        const auto order = static_cast<usize>(bitstring_layout.order_vec[i]);
        const auto stride = order == sublist_layout.cutoff_order ? usize{3} : usize{1};
        const auto visit_index = order_visit_counts[order]++;
        const auto expected_index = visit_index % stride == 0 ? visit_index / stride : INVALID_INDEX;

        REQUIRE(sublist_layout.sublist_index_vec[i] == expected_index);
    }
}
