#pragma once
namespace strata::core { class WeightTable; struct SessionState; }
namespace strata::kernels { class PleTable; }
namespace strata::program::ple_setup {
bool wire_ple(const core::WeightTable& t, core::SessionState& ss, bool native_ple_key);
double ple_direct_rows_per_s(kernels::PleTable& t);
} // namespace strata::program::ple_setup
