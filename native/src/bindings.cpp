// nanobind bindings of the hyphi_native extension.
//
//   has_cuda() -> bool
//   has_metal() -> bool
//   forman_1d(n_nodes, ei, ej, we, device="cpu") -> float64[E]
//
// NumPy arrays come in without a copy. The output array owns its memory through an
// nb::capsule, which frees it when the array expires.

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include "forman.hpp"

namespace nb = nanobind;
using namespace hyphi_native;

namespace {

// Contiguous CPU input arrays; nanobind rejects another dtype or layout.
using EdgeIdx = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using EdgeW = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Move a std::vector into a NumPy array that owns it.
nb::ndarray<nb::numpy, double> own1d(std::vector<double>&& v) {
    const std::size_t n = v.size();
    auto* held = new std::vector<double>(std::move(v));
    nb::capsule owner(held, [](void* p) noexcept {
        delete static_cast<std::vector<double>*>(p);
    });
    return nb::ndarray<nb::numpy, double>(held->data(), {n}, owner);
}

// forman_1d(n_nodes, ei, ej, we, device="cpu") -> float64[E].
nb::object py_forman_1d(int n_nodes, EdgeIdx ei, EdgeIdx ej, EdgeW we,
                        const std::string& device) {
    const std::size_t e = we.shape(0);
    if (ei.shape(0) != e || ej.shape(0) != e) {
        throw std::invalid_argument(
            "forman_1d: ei, ej, and we must have the same length E (got |ei|=" +
            std::to_string(ei.shape(0)) + ", |ej|=" + std::to_string(ej.shape(0)) +
            ", |we|=" + std::to_string(e) + ")");
    }
    if (n_nodes < 0) {
        throw std::invalid_argument("forman_1d: n_nodes must be non-negative");
    }

    // The GPU kernels do not check their input, so it is checked here for every device.
    const std::int32_t* ei_p = ei.data();
    const std::int32_t* ej_p = ej.data();
    const double* we_p = we.data();
    for (std::size_t k = 0; k < e; ++k) {
        if (ei_p[k] < 0 || ei_p[k] >= n_nodes || ej_p[k] < 0 || ej_p[k] >= n_nodes) {
            throw std::invalid_argument(
                "forman_1d: edge endpoint out of range [0, n_nodes) at edge index " +
                std::to_string(k));
        }
        if (ei_p[k] == ej_p[k]) {
            throw std::invalid_argument(
                "forman_1d: self-loops are not supported (edge index " + std::to_string(k) +
                "); drop them first to keep parity with FormanRicci on simple graphs");
        }
        if (!(we_p[k] > 0.0) || !std::isfinite(we_p[k])) {
            throw std::invalid_argument(
                "forman_1d: edge weight must be strictly positive and finite at edge index " +
                std::to_string(k));
        }
    }

    if (e > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "forman_1d: edge count exceeds the int32 limit supported by the device kernels");
    }
    const int n_edges = static_cast<int>(e);
    std::vector<double> curv = forman_1d_dispatch(
        n_nodes, ei_p, ej_p, we_p, n_edges, device);
    return nb::cast(own1d(std::move(curv)));
}

}  // namespace

NB_MODULE(hyphi_native, m) {
    m.doc() = "1d Forman-Ricci curvature for HyPhi: CPU in float64, optionally CUDA "
              "in float64 and Metal in float32.";
    m.attr("__core_version__") = "0.1.0";

    m.def("has_cuda", &has_cuda,
          "Whether the CUDA entry was compiled in (HYPHI_NATIVE_CUDA).");

    m.def("has_metal", &has_metal,
          "Whether the Metal entry was compiled in (HYPHI_NATIVE_METAL).");

    m.def("forman_1d", &py_forman_1d, nb::arg("n_nodes"), nb::arg("ei"), nb::arg("ej"),
          nb::arg("we"), nb::arg("device") = "cpu",
          "Per-edge 1d Forman-Ricci curvature (node weights = 1).\n\n"
          "Parameters\n"
          "----------\n"
          "n_nodes : int\n"
          "    Number of graph nodes.\n"
          "ei, ej : int32 ndarray, shape (E,), C-contiguous, CPU\n"
          "    Endpoint indices of each undirected edge, values in [0, n_nodes).\n"
          "we : float64 ndarray, shape (E,), C-contiguous, CPU\n"
          "    Strictly positive edge weights.\n"
          "device : {'cpu', 'cuda', 'metal'}, default 'cpu'\n"
          "    'cpu' and 'cuda' compute in float64, 'metal' in float32 (relative error "
          "~1e-6). A device that is not compiled in or not present raises a "
          "RuntimeError.\n\n"
          "Returns\n"
          "-------\n"
          "float64 ndarray, shape (E,)\n"
          "    curv[k] = 4 - sqrt(we[k]) * (S[ei[k]] + S[ej[k]]), where "
          "S[v] = sum of 1/sqrt(we) over edges incident to v.");
}
