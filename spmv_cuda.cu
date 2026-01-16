// spmv_cuda.cu — CS406 HW2 CUDA Skeleton
//
// Build (example):
//   nvcc -O3 -std=c++17 spmv_cuda.cu -o spmv_cuda
// Run:
//   ./spmv_cuda path/to/matrix.mtx
//
// You will implement:
//   - device_build_from_global_csr()
//   - spmv_cuda_kernel(...) (may be a controller or call other kernels)
//   - spmv(...): any launches/transfers you need
//
// We provide: CPU MatrixMarket → CSR loader into global CPU arrays.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

static inline uint64_t now_ns() {
    using namespace std::chrono;
    return duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
}
#define CUDA_CHECK(x) do { cudaError_t err=(x); if(err!=cudaSuccess){ \
  std::cerr<<"CUDA "<<cudaGetErrorString(err)<<" @ "<<__FILE__<<":"<<__LINE__<<"\n"; std::exit(1);} } while(0)

// ---------------- CPU-side global CSR ----------------
int G_N = 0;                   // rows
int G_M = 0;                   // cols
std::vector<int>    G_row_ptr; // length: G_N+1
std::vector<int>    G_col_idx; // length: nnz
std::vector<double> G_vals;    // length: nnz

double gflops = 0.0;

// ---------------- Device pointers (you will populate) ----------------
static int    *d_row_ptr = nullptr;
static int    *d_col_idx = nullptr;
static double *d_vals    = nullptr;
static double *d_x       = nullptr;
static double *d_y = nullptr;

static double G_avg_nnz = 0.0;
static double G_cv      = 0.0;

// ---------------- MatrixMarket → CSR loader (CPU) ----------------
static void read_matrix_market_to_global_csr(const std::string& path) {
    std::ifstream fin(path);
    if (!fin) throw std::runtime_error("Cannot open file: " + path);

    std::string header;
    if (!std::getline(fin, header)) throw std::runtime_error("Empty file");
    if (header.rfind("%%MatrixMarket", 0) != 0)
        throw std::runtime_error("Not a MatrixMarket file");

    const bool is_coordinate = (header.find("coordinate") != std::string::npos);
    const bool is_array      = (header.find("array")      != std::string::npos);
    const bool is_pattern    = (header.find("pattern")    != std::string::npos);
    const bool is_symmetric  = (header.find("symmetric")  != std::string::npos);
    const bool is_general    = (header.find("general")    != std::string::npos);

    if (!is_coordinate && !is_array)
        throw std::runtime_error("Only 'coordinate' or 'array' MatrixMarket supported");

    std::string line;
    do {
        if (!std::getline(fin, line)) throw std::runtime_error("Missing size line");
    } while (!line.empty() && line[0] == '%');

    long nrows=0, ncols=0, nz_or_vals=0;
    {
        std::istringstream ss(line);
        if (is_coordinate) {
            if (!(ss >> nrows >> ncols >> nz_or_vals))
                throw std::runtime_error("Bad size line for coordinate");
        } else {
            if (!(ss >> nrows >> ncols))
                throw std::runtime_error("Bad size line for array");
        }
    }

    struct Trip { int r, c; double v; };
    std::vector<Trip> trips;

    if (is_coordinate) {
        if (!is_general && !is_symmetric)
            throw std::runtime_error("Unsupported symmetry flag in coordinate header");
        trips.reserve(is_symmetric ? (size_t)nz_or_vals * 2 : (size_t)nz_or_vals);

        for (long t = 0; t < nz_or_vals; ++t) {
            if (!std::getline(fin, line)) throw std::runtime_error("Unexpected EOF");
            if (line.empty()) { --t; continue; }
            std::istringstream s(line);
            int i, j; double v = 1.0;
            if (!(s >> i >> j)) throw std::runtime_error("Bad coordinate entry");
            if (!is_pattern) { if (!(s >> v)) v = 1.0; }
            --i; --j;
            if (i < 0 || j < 0) continue;
            trips.push_back({i, j, v});
            if (is_symmetric && i != j) trips.push_back({j, i, v});
        }

        G_N = (int)nrows; G_M = (int)ncols;
        std::vector<std::vector<std::pair<int,double>>> rows(G_N);
        for (auto &t : trips) {
            if (t.r >= 0 && t.r < G_N && t.c >= 0 && t.c < G_M)
                rows[t.r].push_back({t.c, t.v});
        }
        G_row_ptr.assign(G_N + 1, 0);
        for (int r = 0; r < G_N; ++r) {
            auto &vec = rows[r];
            std::sort(vec.begin(), vec.end(), [](auto &a, auto &b){ return a.first < b.first; });
            int w = 0;
            for (int u = 0; u < (int)vec.size();) {
                int c = vec[u].first;
                double s = vec[u].second;
                int v = u + 1;
                while (v < (int)vec.size() && vec[v].first == c) { s += vec[v].second; ++v; }
                vec[w++] = {c, s};
                u = v;
            }
            vec.resize(w);
            G_row_ptr[r+1] = G_row_ptr[r] + (int)vec.size();
        }
        const int nnz = G_row_ptr.back();
        G_col_idx.resize(nnz); G_vals.resize(nnz);
        for (int r = 0; r < G_N; ++r) {
            int base = G_row_ptr[r];
            for (int k = 0; k < (int)rows[r].size(); ++k) {
                G_col_idx[base + k] = rows[r][k].first;
                G_vals   [base + k] = rows[r][k].second;
            }
        }
    } else {
        if (ncols != 2)
            throw std::runtime_error("array real general must be N x 2 (edge list)");
        const long N = nrows;
        std::vector<double> colmajor; colmajor.reserve(N * 2);

        while (std::getline(fin, line)) {
            if (line.empty() || line[0] == '%') continue;
            std::istringstream s(line);
            double v;
            if (!(s >> v)) throw std::runtime_error("Bad array value line");
            colmajor.push_back(v);
        }
        if ((long)colmajor.size() != N * 2)
            throw std::runtime_error("Unexpected value count in array file");

        std::vector<int> U(N), V(N);
        for (long r = 0; r < N; ++r) {
            long iu = (long)std::llround(colmajor[(size_t)r + 0 * (size_t)N]);
            long iv = (long)std::llround(colmajor[(size_t)r + 1 * (size_t)N]);
            if (iu <= 0 || iv <= 0) continue;
            U[r] = (int)(iu - 1);
            V[r] = (int)(iv - 1);
        }

        int nmax = 0;
        for (long r = 0; r < N; ++r)
            nmax = std::max(nmax, std::max(U[r], V[r]));
        G_N = G_M = nmax + 1;

        std::vector<std::vector<int>> rows(G_N);
        for (long r = 0; r < N; ++r) {
            if (U[r] >= 0 && U[r] < G_N && V[r] >= 0 && V[r] < G_M)
                rows[U[r]].push_back(V[r]);
        }

        G_row_ptr.assign(G_N + 1, 0);
        for (int i = 0; i < G_N; ++i) {
            auto &vec = rows[i];
            std::sort(vec.begin(), vec.end());
            vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
            G_row_ptr[i+1] = G_row_ptr[i] + (int)vec.size();
        }
        const int nnz = G_row_ptr.back();
        G_col_idx.resize(nnz); G_vals.assign(nnz, 1.0);
        for (int i = 0; i < G_N; ++i) {
            int base = G_row_ptr[i];
            for (int k = 0; k < (int)rows[i].size(); ++k)
                G_col_idx[base + k] = rows[i][k];
        }
    }
}

// --------------- You will build device state here -------------------
static void device_build_from_global_csr() {
    CUDA_CHECK(cudaMalloc((void**)&d_row_ptr, G_row_ptr.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_col_idx, G_col_idx.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_vals,    G_vals.size()    * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_x,       G_M              * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_y,       G_N              * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_row_ptr, G_row_ptr.data(), G_row_ptr.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_idx, G_col_idx.data(), G_col_idx.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vals,    G_vals.data(),    G_vals.size()    * sizeof(double), cudaMemcpyHostToDevice));

    // Calculate statistics for auto-tuning
    G_avg_nnz = (double)G_col_idx.size() / G_N; //average non-zeros per row
    double variance = 0.0;
    for (int i = 0; i < G_N; i++) {
        int len = G_row_ptr[i+1] - G_row_ptr[i]; // length of row i
        double diff = len - G_avg_nnz; // difference from mean
        variance += diff * diff; // accumulate squared difference
    }
    variance /= G_N; // variance
    if (G_avg_nnz > 0) G_cv = sqrt(variance) / G_avg_nnz; // coefficient of variation
    else G_cv = 0.0;

    std::cerr << "Stats: Avg nonzeros per row=" << G_avg_nnz << " CV=" << G_cv << "\n";

    CUDA_CHECK(cudaDeviceSynchronize());
}

// --------------- You will implement your CUDA kernel(s) -------------
__global__ void spmv_kernel(int n, int threads_per_row, const int* row_ptr, const int* col_idx, const double* vals, const double* x, double* y) {
    
    int tid = blockIdx.x * blockDim.x + threadIdx.x; // global thread ID
    int row = tid / threads_per_row; // row this thread is working on
    int lane = tid % threads_per_row; // lane within the row

    if (row < n) {
        int start = row_ptr[row]; // start index of the row
        int end   = row_ptr[row + 1]; // end index of the row
        
        double sum = 0.0;

        // Coalesced access
        for (int i = start + lane; i < end; i += threads_per_row) {
            sum += vals[i] * __ldg(&x[col_idx[i]]); // use __ldg for read-only cache
        }

        // Warp reduction
        unsigned mask = __activemask(); // get active threads mask
        if (threads_per_row >= 32) sum += __shfl_down_sync(mask, sum, 16); // reduce within warp
        if (threads_per_row >= 16) sum += __shfl_down_sync(mask, sum, 8);
        if (threads_per_row >= 8)  sum += __shfl_down_sync(mask, sum, 4);
        if (threads_per_row >= 4)  sum += __shfl_down_sync(mask, sum, 2);
        if (threads_per_row >= 2)  sum += __shfl_down_sync(mask, sum, 1);

        if (lane == 0) {
            y[row] = sum; // write result for the row
        }
    }
}

// --------------- Host wrapper that calls your kernel(s) -------------
const int BLOCK_SIZE = 1024; // number of threads per block
static double spmv(int iterations) {
    // 1. Auto-tuning (Calculated ONCE, not 50 times)
    int threads_per_row;

    if (G_cv >= 2.0) { // High variability
        if (G_avg_nnz >= 16.0) threads_per_row = 32;
        else if (G_avg_nnz >= 8.0) threads_per_row = 16;
        else threads_per_row = 8;
    }
    else if (G_cv >= 1.0) { // Medium variability
        if (G_avg_nnz >= 16.0) threads_per_row = 16;
        else if (G_avg_nnz >= 8.0) threads_per_row = 8;
        else threads_per_row = 4;
    }
    else { // Low variability 
        if (G_avg_nnz >= 16.0) threads_per_row = 16;
        else if (G_avg_nnz >= 8.0) threads_per_row = 8;
        else if (G_avg_nnz >= 4.0) threads_per_row = 4;
        else threads_per_row = 2;
    }
    
    size_t total_threads = (size_t)G_N * threads_per_row;
    int grid_size = (int)((total_threads + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    // 4. The Loop (Compute -> Swap)
    for (int i = 0; i < iterations; ++i) {
        spmv_kernel<<<grid_size, BLOCK_SIZE>>>(
            G_N, threads_per_row, d_row_ptr, d_col_idx, d_vals, d_x, d_y
        );
        // Pointer Swap: d_y becomes input, d_x becomes output for next turn
        std::swap(d_x, d_y);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    // Return average seconds per iteration
    // (Total Time / Iterations) / 1000 to get seconds
    return (milliseconds / 1000.0) / iterations;
}
// --------------- Cleanup (we do this) ------------------------------
static void device_free_all() {
    if (d_row_ptr) { CUDA_CHECK(cudaFree(d_row_ptr)); d_row_ptr = nullptr; }
    if (d_col_idx) { CUDA_CHECK(cudaFree(d_col_idx)); d_col_idx = nullptr; }
    if (d_vals)    { CUDA_CHECK(cudaFree(d_vals));    d_vals    = nullptr; }
    if (d_x)       { CUDA_CHECK(cudaFree(d_x));       d_x       = nullptr; }
    if (d_y)       { CUDA_CHECK(cudaFree(d_y));       d_y       = nullptr; }
}

// ------------------------------- main -------------------------------
int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: ./spmv_cuda path/to/matrix.mtx\n";
        return 1;
    }
    const std::string path = argv[1];

    std::cerr << "[load] " << path << "\n";
    read_matrix_market_to_global_csr(path);
    const size_t nnz = G_col_idx.size();
    std::cerr << "Matrix: n=" << G_N << " m=" << G_M << " nnz=" << nnz << "\n";

    if (G_N == 0 || G_M == 0 || nnz == 0) {
        std::cerr << "Empty/invalid matrix.\n";
        return 1;
    }

    std::vector<double> x(G_M, 1.0), y(G_N, 0.0);
    const int ITERATIONS = 50;

    device_build_from_global_csr();

    // 1. Initial Copy (Done ONCE before the benchmark loop)
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), x.size() * sizeof(double), cudaMemcpyHostToDevice));
    
    // Sync before timing starts
    CUDA_CHECK(cudaDeviceSynchronize());

    double avg_sec_per_iter = spmv(ITERATIONS);

    CUDA_CHECK(cudaMemcpy(y.data(), d_x, y.size() * sizeof(double), cudaMemcpyDeviceToHost));

    // 4. Metrics
    // Calculate Total Time effectively used for the formula
    double total_sec_for_50 = avg_sec_per_iter * ITERATIONS;
    
    gflops = (2.0 * (double)nnz * ITERATIONS) / (total_sec_for_50 * 1e9);
    
    double chk = 0.0; 
    for (double v : y) chk += v;
    
    std::cout.setf(std::ios::fixed);
    std::cout << "Avg Time (ms): " << std::setprecision(6) << (avg_sec_per_iter * 1000.0) 
              << " (for " << ITERATIONS << " iterations)\n";
    std::cout << "Avg Gflops=" << gflops << "\nChecksum=" << chk << "\n";

    device_free_all();
    return 0;
}