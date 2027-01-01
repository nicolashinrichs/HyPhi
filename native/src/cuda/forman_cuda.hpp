// forman_cuda.hpp - CUDA host entry for 1d Forman-Ricci edge curvature (float64).
//
// Authored by Felipe Engelberger.
//
// Not compiled or run yet; see README.md.

#ifndef HYPHI_NATIVE_CUDA_FORMAN_CUDA_HPP
#define HYPHI_NATIVE_CUDA_FORMAN_CUDA_HPP

#include <cstdint>

namespace hyphi_native {

// Compute 1d Forman-Ricci curvature for every undirected weighted edge on a CUDA
// device, in double precision (formula in forman.hpp).
//
// Parameters (host pointers):
//   n_nodes : number of graph nodes; defines the length of the internal S array.
//   ei, ej  : int32 endpoint indices for each of the n_edges edges, length n_edges.
//             Each index must satisfy 0 <= idx < n_nodes.
//   we      : float64 edge weights, length n_edges. Must be strictly positive
//             (the closed form divides by sqrt(we)).
//   n_edges : number of edges (E).
//   out     : float64 output buffer, length n_edges, filled with out[k] above.
//
// Throws std::runtime_error if no CUDA device is present or a CUDA call fails.
void compute_forman_1d_cuda(int n_nodes, const std::int32_t* ei,
                            const std::int32_t* ej, const double* we, int n_edges,
                            double* out);

}  // namespace hyphi_native

#endif  // HYPHI_NATIVE_CUDA_FORMAN_CUDA_HPP
