#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "field/primitives/babybear.cuh"
#include "utils/basic_utils.h"

// -----------------------------------------------------------------------------
// BipartiteExpander – Unified host/device representation
// -----------------------------------------------------------------------------
// - All data stored behind d_weights / d_indices / d_row_ptr
// - Host version: pointers point to malloc'd / new'd host memory
// - Device version: pointers point to cudaMalloc'd device memory
// - destroy() frees the correct memory based on context
// -----------------------------------------------------------------------------
template <typename F>
class BipartiteExpander {
 public:
  // -------------------------------------------------------------------------
  // Host-only factory: builds graph in **host memory** using raw pointers
  // -------------------------------------------------------------------------
  __host__ static BipartiteExpander generate_host_graph(
      int lhs_nodes, int rhs_nodes, int c, int pad = 0,
      unsigned int seed = 42) {
    if (lhs_nodes <= 0 || rhs_nodes <= 0 || c <= 0)
      throw std::invalid_argument("lhs_nodes, rhs_nodes, c must be positive");
    if (pad < 0)
      throw std::invalid_argument("pad must be non-negative");

    int n = lhs_nodes;
    int m = rhs_nodes;

    int d = c / ((double)m / lhs_nodes);  // nominal RHS degree
    std::srand(seed);

    struct Edge {
      int l;
      F w;
    };
    std::vector<std::vector<Edge>> adj_R_to_L(m);
    std::vector<int> L_deg(n, 0);

    // 1. R → d distinct L (rejection sampling)
    for (int r = 0; r < m; ++r) {
      std::unordered_set<int> used;
      used.reserve(d);
      while (used.size() < static_cast<size_t>(d)) {
        int l = std::rand() % n;
        if (used.insert(l).second) {
          F w = F::rand_host();
          adj_R_to_L[r].push_back({l, w});
          L_deg[l]++;
        }
      }
    }

    // 2. Enforce min degree c on L
    for (int l = 0; l < n; ++l) {
      if (L_deg[l] >= c)
        continue;
      int needed = c - L_deg[l];
      std::vector<int> free_R;
      free_R.reserve(m);
      for (int r = 0; r < m; ++r) {
        bool connected = false;
        for (const auto& e : adj_R_to_L[r]) {
          if (e.l == l) {
            connected = true;
            break;
          }
        }
        if (!connected)
          free_R.push_back(r);
      }
      if (free_R.size() < static_cast<size_t>(needed))
        throw std::runtime_error("Not enough free R-nodes");

      std::unordered_set<int> used_R;
      used_R.reserve(needed);
      while (used_R.size() < static_cast<size_t>(needed)) {
        int idx = std::rand() % static_cast<int>(free_R.size());
        int r = free_R[idx];
        if (used_R.insert(r).second) {
          F w = F::rand_host();
          adj_R_to_L[r].push_back({l, w});
          L_deg[l]++;
        }
      }
    }

    // ---- Compute natural max_rhs_degree ----
    int natural_max_d = 0;
    for (const auto& row : adj_R_to_L)
      natural_max_d = std::max(natural_max_d, static_cast<int>(row.size()));

    // ---- Padding logic ----
    int target_degree = natural_max_d;
    if (pad > 0) {
      if (pad < natural_max_d)
        throw std::runtime_error(
            "Requested pad is smaller than the natural max_rhs_degree");
      target_degree = pad;
    }

    // ---- Build padded CSR in host memory (raw arrays) ----
    const int rows = m;
    const int cols_per_row = target_degree;
    const int nnz = rows * cols_per_row;

    F* h_weights = new F[nnz]();
    int* h_indices = new int[nnz]();
    int* h_row_ptr = new int[rows + 1]();

    for (int r = 0; r < rows; ++r) {
      h_row_ptr[r] = r * cols_per_row;
      const auto& real_edges = adj_R_to_L[r];
      const int real_cnt = static_cast<int>(real_edges.size());
      for (int i = 0; i < real_cnt; ++i) {
        h_weights[h_row_ptr[r] + i] = real_edges[i].w;
        h_indices[h_row_ptr[r] + i] = real_edges[i].l;
      }
      // padding entries remain zero / -1
      for (int i = real_cnt; i < cols_per_row; ++i) {
        h_indices[h_row_ptr[r] + i] = -1;
      }
    }
    h_row_ptr[rows] = nnz;

    // Construct host object
    BipartiteExpander g;
    g.n_ = n;
    g.m_ = m;
    g.c_ = c;
    g.d_ = d;
    g.max_d_ = target_degree;
    g.nnz_ = nnz;

    // Assign raw host pointers
    g.d_weights = h_weights;
    g.d_indices = h_indices;
    g.d_row_ptr = h_row_ptr;

    return g;
  }

  // -------------------------------------------------------------------------
  // Copy to device → returns device-resident object (caller owns)
  // -------------------------------------------------------------------------
  __host__ BipartiteExpander to_device() const {
    if (!d_weights || !d_indices || !d_row_ptr)
      throw std::runtime_error("Host data not initialized");

    F* dev_weights = nullptr;
    int* dev_indices = nullptr;
    int* dev_row_ptr = nullptr;

    // Allocate device memory
    CUDA_CALL(cudaMalloc(&dev_weights, nnz_ * sizeof(F)));
    CUDA_CALL(cudaMalloc(&dev_indices, nnz_ * sizeof(int)));
    CUDA_CALL(cudaMalloc(&dev_row_ptr, (m_ + 1) * sizeof(int)));

    // ---------------------------------------------------------------------
    // 1. Copy indices and row_ptr (no change)
    // ---------------------------------------------------------------------
    CUDA_CALL(cudaMemcpy(dev_indices, d_indices, nnz_ * sizeof(int),
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(dev_row_ptr, d_row_ptr, (m_ + 1) * sizeof(int),
                         cudaMemcpyHostToDevice));

    // ---------------------------------------------------------------------
    // 2. Transpose last two dimensions: (max_d_, FSIZE) → (FSIZE, max_d_)
    //    Treat F as uint8_t[FSIZE]
    // ---------------------------------------------------------------------
    // const int FSIZE = F::TLC * sizeof(uint32_t);
    // const int rows = m_;
    // const int cols = max_d_;
    // uint8_t* h_weights_u8 = reinterpret_cast<uint8_t*>(d_weights);
    // std::vector<uint8_t> transposed(nnz_ * sizeof(F));  // m_ * max_d_ * FSIZE
    // uint8_t* h_transposed = transposed.data();

    // for (int r = 0; r < rows; ++r) {
    //   const int base = r * cols * FSIZE;

    //   for (int i = 0; i < cols; ++i) {
    //     for (int k = 0; k < FSIZE; ++k) {
    //       h_transposed[base + k * cols + i] =
    //           h_weights_u8[base + i * FSIZE + k];
    //     }
    //   }
    // }

    // ---------------------------------------------------------------------
    // 3. Copy transposed data to device
    // ---------------------------------------------------------------------
    CUDA_CALL(cudaMemcpy(dev_weights, d_weights, nnz_ * sizeof(F),
                         cudaMemcpyHostToDevice));

    // ---------------------------------------------------------------------
    // 4. Build conv-extended weights (Utils::extend per scalar) and copy.
    //    Required for the WGMMA S32U8U8 scalar-vector kernel.
    //    Layout: nnz_ scalars × (2*FSIZE rows × FSIZE cols) = nnz_ × 2048 B for BabyBear8.
    // ---------------------------------------------------------------------
    constexpr size_t FSIZE = sizeof(F);
    constexpr size_t EXT_PER = 2 * FSIZE * FSIZE;
    uint8_t* dev_weights_ext_p = nullptr;
    const size_t ext_bytes = static_cast<size_t>(nnz_) * EXT_PER;
    CUDA_CALL(cudaMalloc(&dev_weights_ext_p, ext_bytes));

    std::vector<uint8_t> ext_host(ext_bytes);
    for (int k = 0; k < nnz_; ++k) {
      Utils::extend(d_weights[k], ext_host.data() + static_cast<size_t>(k) * EXT_PER);
    }
    CUDA_CALL(cudaMemcpy(dev_weights_ext_p, ext_host.data(), ext_bytes,
                         cudaMemcpyHostToDevice));

    // ---------------------------------------------------------------------
    // 5. Build and return device object
    // ---------------------------------------------------------------------
    BipartiteExpander dev_obj = *this;
    dev_obj.d_weights = dev_weights;
    dev_obj.d_indices = dev_indices;
    dev_obj.d_row_ptr = dev_row_ptr;
    dev_obj.d_weights_ext = dev_weights_ext_p;

    return dev_obj;
  }

  // -------------------------------------------------------------------------
  // Destructor – frees memory based on execution context
  // -------------------------------------------------------------------------
  __host__ void destroy() {
    // Host side: free host memory (allocated with new[])
    delete[] d_weights;
    delete[] d_indices;
    delete[] d_row_ptr;

    // Null out to prevent double-free
    d_weights = nullptr;
    d_indices = nullptr;
    d_row_ptr = nullptr;
  }

  __host__ void destroy_device() {
    // Device side: free device memory
    if (d_weights)
      CUDA_CALL(cudaFree(d_weights));
    if (d_indices)
      CUDA_CALL(cudaFree(d_indices));
    if (d_row_ptr)
      CUDA_CALL(cudaFree(d_row_ptr));
    if (d_weights_ext)
      CUDA_CALL(cudaFree(d_weights_ext));
  }

  // -------------------------------------------------------------------------
  // Get row r (RHS node) – works on host or device
  // -------------------------------------------------------------------------
  __device__ __host__ void get_row(int r, const F*& weights,
                                   const int*& indices, int& count) const {
    if (r < 0 || r >= m_) {
      count = 0;
      weights = nullptr;
      indices = nullptr;
      return;
    }
    int start = d_row_ptr[r];
    int end = d_row_ptr[r + 1];
    count = end - start;
    weights = d_weights + start;
    indices = d_indices + start;
  }

  // Accessors
  __host__ __device__ int num_left() const { return n_; }
  __host__ __device__ int num_right() const { return m_; }
  __host__ __device__ int lhs_degree() const { return c_; }
  __host__ __device__ int rhs_degree() const { return d_; }
  __host__ __device__ int max_rhs_degree() const { return max_d_; }
  __host__ __device__ int nnz() const { return nnz_; }

  F* d_weights = nullptr;
  int* d_indices = nullptr;
  int* d_row_ptr = nullptr;

  // Conv-format extended weights (device-only, populated by to_device()).
  // Layout: nnz × (2*FSIZE × FSIZE) bytes — one Utils::extend() output per scalar.
  uint8_t* d_weights_ext = nullptr;

  // Metadata
  int n_, m_, c_, d_, max_d_;
  int nnz_;
};