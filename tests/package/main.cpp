#include <fgbs/fgbs_cumulants.hpp>
#include <fgbs/fgbs_layout.hpp>
#include <fgbs/fgbs_sampler.hpp>
#include <fgbs/fgbs_stats.hpp>

#include <type_traits>

#if FGBS_GPU_ENABLED
using GenerateSamplesFn = decltype(&fgbs::gpu::generate_samples<4>);
using ComputeCumulantsFn = decltype(&fgbs::gpu::compute_cumulants<4>);
using EstimateCorrelatorsFn = decltype(&fgbs::gpu::estimate_sample_correlator_sublists<4>);
#else
using GenerateSamplesFn = decltype(&fgbs::cpu::generate_samples<4>);
using ComputeCumulantsFn = decltype(&fgbs::cpu::compute_cumulants<4>);
using EstimateCorrelatorsFn = decltype(&fgbs::cpu::estimate_sample_correlator_sublists<4>);
#endif

static_assert(std::is_pointer_v<GenerateSamplesFn>);
static_assert(std::is_pointer_v<ComputeCumulantsFn>);
static_assert(std::is_pointer_v<EstimateCorrelatorsFn>);

int main() {
    auto layout_result = fgbs::generate_bitstring_layout<4>(2);
    if (!layout_result.ok()) {
        return 1;
    }

    return layout_result.value().len == 11 ? 0 : 1;
}
