// forman_cuda.cu - CUDA kernels for 1d Forman-Ricci edge curvature (float64).
//
// Authored by Felipe Engelberger.
//
// Formula in forman.hpp. Not compiled or run yet; see README.md.
//
// Two edges can meet at the same node, so the sum over the edges uses atomicAdd on
// double, which needs compute capability >= 6.0 (Pascal and newer). Both kernels run one
// thread per edge, 256 threads per block.

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "forman_cuda.hpp"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 600)
#error "forman_cuda.cu requires CUDA compute capability >= 6.0 for double atomicAdd"
#endif

namespace hyphi_native {

namespace {

// Threads per block for both edge-parallel kernels (one thread per edge).
constexpr int kThreadsPerBlock = 256;

// Turn a CUDA error into a C++ exception that names the failing call.
inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

// Device buffer that frees its memory in the destructor. It can be moved, not copied.
template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        // cudaMalloc of 0 bytes is implementation-defined, so take at least one element.
        const std::size_t bytes = (count_ ? count_ : 1) * sizeof(T);
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes), "cudaMalloc");
    }

    ~DeviceBuffer() {
        if (ptr_) {
            cudaFree(ptr_);  // an error is ignored, because a destructor must not throw
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr_) cudaFree(ptr_);
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    T* get() const { return ptr_; }
    std::size_t size() const { return count_; }

    // Upload count_ elements from a host pointer (host to device).
    void upload(const T* host) {
        cuda_check(cudaMemcpy(ptr_, host, count_ * sizeof(T), cudaMemcpyHostToDevice),
                   "cudaMemcpy H2D");
    }

    // Download count_ elements into a host pointer (device to host).
    void download(T* host) const {
        cuda_check(cudaMemcpy(host, ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost),
                   "cudaMemcpy D2H");
    }

    // Fill the buffer with zeros.
    void zero() {
        cuda_check(cudaMemset(ptr_, 0, count_ * sizeof(T)), "cudaMemset");
    }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

}  // namespace

// Kernel 1: add 1 / sqrt(we[k]) to S at both ends of every edge. S must be zero before.
__global__ void k_accumulate_S(const std::int32_t* __restrict__ ei,
                               const std::int32_t* __restrict__ ej,
                               const double* __restrict__ we, int n_edges,
                               double* __restrict__ S) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_edges) return;
    const double inv_sqrt = 1.0 / sqrt(we[k]);
    atomicAdd(&S[ei[k]], inv_sqrt);
    atomicAdd(&S[ej[k]], inv_sqrt);
}

// Kernel 2: out[k] = 4 - sqrt(we[k]) * (S[ei[k]] + S[ej[k]]). It reads the finished S: both
// kernels are launched on the default stream, which runs them in order.
__global__ void k_edge_curv(const std::int32_t* __restrict__ ei,
                            const std::int32_t* __restrict__ ej,
                            const double* __restrict__ we,
                            const double* __restrict__ S, int n_edges,
                            double* __restrict__ out) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_edges) return;
    out[k] = 4.0 - sqrt(we[k]) * (S[ei[k]] + S[ej[k]]);
}

// Host entry: upload the edge arrays, run the two kernels, download the result.
void compute_forman_1d_cuda(int n_nodes, const std::int32_t* ei,
                            const std::int32_t* ej, const double* we, int n_edges,
                            double* out) {
    // cudaGetDeviceCount returns an error without a driver, and 0 without a GPU.
    int device_count = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&device_count);
    if (count_err != cudaSuccess || device_count == 0) {
        const char* reason = (count_err != cudaSuccess)
                                 ? cudaGetErrorString(count_err)
                                 : "no CUDA-capable device detected";
        throw std::runtime_error(
            std::string("CUDA Forman path requested but unavailable: ") + reason +
            ". Rebuild hyphi_native with CUDA on a host with an NVIDIA GPU, or use "
            "device=\"cpu\".");
    }

    // A graph without edges.
    if (n_edges <= 0) return;

    const std::size_t n_e = static_cast<std::size_t>(n_edges);
    const std::size_t n_v = static_cast<std::size_t>(n_nodes > 0 ? n_nodes : 1);

    DeviceBuffer<std::int32_t> d_ei(n_e);
    DeviceBuffer<std::int32_t> d_ej(n_e);
    DeviceBuffer<double> d_we(n_e);
    d_ei.upload(ei);
    d_ej.upload(ej);
    d_we.upload(we);

    DeviceBuffer<double> d_S(n_v);
    d_S.zero();

    DeviceBuffer<double> d_out(n_e);

    const int grid = (n_edges + kThreadsPerBlock - 1) / kThreadsPerBlock;

    k_accumulate_S<<<grid, kThreadsPerBlock>>>(d_ei.get(), d_ej.get(), d_we.get(),
                                               n_edges, d_S.get());
    cuda_check(cudaGetLastError(), "k_accumulate_S launch");

    k_edge_curv<<<grid, kThreadsPerBlock>>>(d_ei.get(), d_ej.get(), d_we.get(),
                                            d_S.get(), n_edges, d_out.get());
    cuda_check(cudaGetLastError(), "k_edge_curv launch");

    // Wait for both kernels; an error of a launch shows here.
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    d_out.download(out);
}

}  // namespace hyphi_native
