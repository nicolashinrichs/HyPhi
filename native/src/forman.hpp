// 1d Forman-Ricci curvature: declarations of the hyphi_native extension.
//
// For undirected weighted edges (ei[k], ej[k]) with weight we[k] and node weights 1:
//
//     inv_sqrt[k] = 1 / sqrt(we[k])
//     S[v]        = sum of inv_sqrt[k] over all edges k incident to node v
//     curv[k]     = 4 - sqrt(we[k]) * (S[ei[k]] + S[ej[k]])
//
// This is the closed form of GraphRicciCurvature.FormanRicci(method="1d"); in float64 the
// two agree to 1e-13. The CPU and CUDA entries compute in float64, the Metal entry in
// float32 (relative error ~1e-6), because Metal has no general double support.
//
// The accelerator entries take plain pointers and lengths: the .cu and metal-cpp files are
// built by other compilers and must not depend on the ABI of <span>. The caller checks the
// lengths.
//
// The CUDA entry has not been compiled or run yet; see README.md.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hyphi_native {

// CPU entry in double precision. The inputs are separate arrays of length n_edges;
// `out` is allocated by the caller and written in edge order.
//
//   n_nodes : number of graph nodes (S is length n_nodes)
//   ei, ej  : int32 endpoint indices, length n_edges, values in [0, n_nodes)
//   we      : float64 edge weights, length n_edges, strictly positive
//   n_edges : edge count E
//   out     : float64 output buffer, length n_edges (per-edge curvature)
void compute_forman_1d_cpu(int n_nodes, const std::int32_t* ei, const std::int32_t* ej,
                           const double* we, int n_edges, double* out);

#ifdef HYPHI_NATIVE_CUDA
// CUDA entry in double precision (src/cuda/forman_cuda.cu). Throws std::runtime_error
// if no CUDA device is present or a CUDA call fails; the Python wrapper then falls back
// to the CPU.
void compute_forman_1d_cuda(int n_nodes, const std::int32_t* ei, const std::int32_t* ej,
                            const double* we, int n_edges, double* out);
#endif

#ifdef HYPHI_NATIVE_METAL
// Metal entry in single precision (src/metal/forman_metal.cpp, metal-cpp). Computes in
// float32 and widens the result to float64. Throws std::runtime_error if no Metal device
// is present or a Metal call fails; the Python wrapper then falls back to the CPU.
// metal_device_available() says whether a Metal device is present.
void compute_forman_1d_metal(std::size_t n_nodes, const std::int32_t* ei,
                             const std::int32_t* ej, const double* we,
                             std::size_t n_edges, double* out);
bool metal_device_available();
#endif

// Whether the CUDA or the Metal entry was compiled in. Whether a device is present shows
// when the entry runs.
bool has_cuda();
bool has_metal();

// Compute the curvature of every edge on "cpu", "cuda" or "metal". Throws
// std::runtime_error for a device that was not compiled in or is not present; the Python
// wrapper then falls back to the CPU.
std::vector<double> forman_1d_dispatch(int n_nodes, const std::int32_t* ei,
                                       const std::int32_t* ej, const double* we,
                                       int n_edges, const std::string& device);

}  // namespace hyphi_native
