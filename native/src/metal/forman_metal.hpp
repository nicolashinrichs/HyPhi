// 1d Forman-Ricci curvature: Apple Metal host declaration (metal-cpp, float32).
//
// Authored by Felipe Engelberger.

#ifndef HYPHI_NATIVE_METAL_FORMAN_METAL_HPP
#define HYPHI_NATIVE_METAL_FORMAN_METAL_HPP

#include <cstddef>
#include <cstdint>

namespace hyphi_native {

// Compute the 1d Forman-Ricci curvature of every edge on the Apple Metal GPU in float32
// (formula in forman.hpp).
//
// Inputs (contiguous, length n_edges):
//   ei, ej : int32 edge endpoints, node indices in [0, n_nodes).
//   we     : edge weights as double on input; cast to float32 on the device.
// Output (length n_edges):
//   out    : per-edge curvature, widened from the device float32 result to double.
//
// Throws std::runtime_error if no Metal device is present or a Metal resource (library,
// pipeline, buffer, command buffer) cannot be created.
void compute_forman_1d_metal(std::size_t n_nodes,
                             const std::int32_t* ei,
                             const std::int32_t* ej,
                             const double* we,
                             std::size_t n_edges,
                             double* out);

// Whether this machine has a default Metal device.
bool metal_device_available();

}  // namespace hyphi_native

#endif  // HYPHI_NATIVE_METAL_FORMAN_METAL_HPP
