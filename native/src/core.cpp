// 1d Forman-Ricci curvature: CPU entry and device dispatcher (formula in forman.hpp).
//
// The sum over the edges runs in a fixed order, so the CPU result is the same in every
// run. The raw pointer arguments match the accelerator entries; the nanobind layer
// checks lengths and types.

#include "forman.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace hyphi_native {

void compute_forman_1d_cpu(int n_nodes, const std::int32_t* ei, const std::int32_t* ej,
                           const double* we, int n_edges, double* out) {
    if (n_edges == 0) {
        return;  // a graph without edges
    }
    if (n_nodes <= 0) {
        throw std::runtime_error(
            "compute_forman_1d_cpu: n_nodes must be positive when n_edges > 0");
    }

    // S[v] = sum of 1/sqrt(we) over the edges at node v.
    std::vector<double> s(static_cast<std::size_t>(n_nodes), 0.0);
    std::vector<double> inv_sqrt(static_cast<std::size_t>(n_edges), 0.0);

    for (int k = 0; k < n_edges; ++k) {
        const double w = we[k];
        if (!(w > 0.0)) {
            throw std::runtime_error(
                "compute_forman_1d_cpu: edge weight must be strictly positive (got a "
                "non-positive or NaN weight at edge index " + std::to_string(k) + ")");
        }
        const int u = ei[k];
        const int v = ej[k];
        if (u < 0 || u >= n_nodes || v < 0 || v >= n_nodes) {
            throw std::runtime_error(
                "compute_forman_1d_cpu: edge endpoint out of range at edge index " +
                std::to_string(k) + " (endpoints must lie in [0, n_nodes))");
        }
        const double q = 1.0 / std::sqrt(w);
        inv_sqrt[static_cast<std::size_t>(k)] = q;
        s[static_cast<std::size_t>(u)] += q;
        s[static_cast<std::size_t>(v)] += q;
    }

    // curv[k] = 4 - sqrt(we[k]) * (S[ei[k]] + S[ej[k]]).
    for (int k = 0; k < n_edges; ++k) {
        const double w = we[k];
        const double su = s[static_cast<std::size_t>(ei[k])];
        const double sv = s[static_cast<std::size_t>(ej[k])];
        out[k] = 4.0 - std::sqrt(w) * (su + sv);
    }
}

bool has_cuda() {
#ifdef HYPHI_NATIVE_CUDA
    return true;
#else
    return false;
#endif
}

bool has_metal() {
#ifdef HYPHI_NATIVE_METAL
    return true;
#else
    return false;
#endif
}

std::vector<double> forman_1d_dispatch(int n_nodes, const std::int32_t* ei,
                                       const std::int32_t* ej, const double* we,
                                       int n_edges, const std::string& device) {
    std::vector<double> out(static_cast<std::size_t>(n_edges < 0 ? 0 : n_edges), 0.0);

    if (device == "cpu") {
        compute_forman_1d_cpu(n_nodes, ei, ej, we, n_edges, out.data());
        return out;
    }

    if (device == "cuda") {
#ifdef HYPHI_NATIVE_CUDA
        compute_forman_1d_cuda(n_nodes, ei, ej, we, n_edges, out.data());
        return out;
#else
        throw std::runtime_error(
            "device='cuda' requested but hyphi_native was built without CUDA. Rebuild "
            "with `pip install ./native -C cmake.define.HYPHI_NATIVE_CUDA=ON` on a "
            "machine with nvcc, or use device='cpu'.");
#endif
    }

    if (device == "metal") {
#ifdef HYPHI_NATIVE_METAL
        // The metal-cpp entry takes std::size_t lengths; widen our int counts.
        compute_forman_1d_metal(static_cast<std::size_t>(n_nodes), ei, ej, we,
                                static_cast<std::size_t>(n_edges), out.data());
        return out;
#else
        throw std::runtime_error(
            "device='metal' requested but hyphi_native was built without Metal. Rebuild "
            "with `pip install ./native -C cmake.define.HYPHI_NATIVE_METAL=ON` on Apple "
            "Silicon with the Metal toolchain, or use device='cpu'.");
#endif
    }

    throw std::runtime_error(
        "unknown device '" + device + "'; expected one of {'cpu', 'cuda', 'metal'}");
}

}  // namespace hyphi_native
