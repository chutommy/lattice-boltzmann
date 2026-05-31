#include "lbm.hh"

#include <algorithm>
#include <cstdio>
#include <cuda_runtime.h>

// D2Q9 lattice constants. Indexing convention used throughout:
//   0: rest         5: NE
//   1: E            6: NW
//   2: N            7: SW
//   3: W            8: SE
//   4: S
const int LBM::cx[9] = { 0,  1,  0, -1,  0,  1, -1, -1,  1};
const int LBM::cy[9] = { 0,  0,  1,  0, -1,  1,  1, -1, -1};

const float LBM::w[9] = {
  4.0f / 9.0f,
  1.0f / 9.0f,  1.0f / 9.0f,  1.0f / 9.0f,  1.0f / 9.0f,
  1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f
};

const int LBM::opp[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};

// Read-only caching strategy:
//  - constants (cx, cy, w) - __constant__ memory
//  - solid mask - __ldg() texture memory (locality)
__constant__ int   d_cx[9];
__constant__ int   d_cy[9];
__constant__ float d_w [9];

#define CUDA_CHECK(call) do {                              \
    cudaError_t err = (call);                              \
    if (err != cudaSuccess) {                              \
      fprintf(stderr, "CUDA error at %s:%d: %s\n",         \
              __FILE__, __LINE__,                          \
              cudaGetErrorString(err));                    \
      exit(EXIT_FAILURE);                                  \
    }                                                      \
  } while (0)

// KERNELS

__global__ static void
init_kernel(float * f, const uint8_t * solid,
            int nx, int ny, float u_in)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;

    const size_t N = size_t(nx) * size_t(ny);
    const size_t k = y * size_t(nx) + x;

    const float ux = __ldg(&solid[k]) ? 0.0f : u_in;
    const float u2 = ux * ux;  // uy = 0

    #pragma unroll 9
    for (int i = 0; i < 9; ++i) {
      const float cu  = d_cx[i] * ux;  // d_cy[i] * uy = 0
      f[i * N + k] = d_w[i] * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * u2);  // rho = 1.0
    }
}

// Fused collide + bounce-back + PUSH-stream kernel.
__global__ static void
fused_collide_stream_kernel(const float * __restrict__ f_src,
                                  float * __restrict__ f_dst,
                                  const uint8_t * __restrict__ solid,
                                  int nx, int ny,
                                  float inv_tau)
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= nx || y >= ny) return;

  const size_t N = size_t(nx) * size_t(ny);
  const size_t k = y * size_t(nx) + x;

  // Load 3x3 neighborhood.
  float fi[9];
  #pragma unroll 9
  for (int i = 0; i < 9; ++i) fi[i] = f_src[i * N + k];

  // Macroscopic moments + BGK collision.
  float rho = 0.0f, mx = 0.0f, my = 0.0f;
  #pragma unroll 9
  for (int i = 0; i < 9; ++i) {
    rho += fi[i];
    mx  += d_cx[i] * fi[i];
    my  += d_cy[i] * fi[i];
  }
  const float ux = (rho > 0.0f) ? mx / rho : 0.0f;
  const float uy = (rho > 0.0f) ? my / rho : 0.0f;
  const float u2 = ux * ux + uy * uy;

  // Collide.
  #pragma unroll 9
  for (int i = 0; i < 9; ++i) {
    const float cu  = d_cx[i] * ux + d_cy[i] * uy;
    const float feq = d_w[i] * rho * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * u2);
    fi[i] += -inv_tau * (fi[i] - feq);
  }

  // Bounce-back.
  if (__ldg(&solid[k])) {
    float t;
    t = fi[1];  fi[1]=fi[3];  fi[3] = t;
    t = fi[2];  fi[2]=fi[4];  fi[4] = t;
    t = fi[5];  fi[5]=fi[7];  fi[7] = t;
    t = fi[6];  fi[6]=fi[8];  fi[8] = t;
  }

  // PUSH-based streaming.
  #pragma unroll 9
  for (int i = 0; i < 9; ++i) {
    const int tx = x + d_cx[i];
    const int ty = y + d_cy[i];
    if (tx >= 0 && tx < nx && ty >= 0 && ty < ny)
      f_dst[i * N + size_t(ty) * size_t(nx) + size_t(tx)] = fi[i];

    // PULL-based streaming for out-of-boundary components.
    const int sx = x - d_cx[i];
    const int sy = y - d_cy[i];
    if (sx < 0 || sx >= nx || sy < 0 || sy >= ny)
      f_dst[i * N + k] = fi[i];
  }
}

// Inlet (x=0) + outlet (x=nx-1) boundary kernel.
__global__ static void
inlet_outlet_kernel(float * __restrict__ f,
                    const uint8_t * __restrict__ solid,
                    int nx, int ny, float u_in)
{
  const int y = blockIdx.x * blockDim.x + threadIdx.x;
  if (y >= ny) return;

  const size_t N     = size_t(nx) * size_t(ny);
  const size_t row   = size_t(y) * size_t(nx);
  const size_t k_in  = row;                   // (0,    y)
  const size_t k_pre = row + size_t(nx - 2);  // (nx-2, y)
  const size_t k_out = row + size_t(nx - 1);  // (nx-1, y)

  // Inlet.
  if (!__ldg(&solid[k_in])) {
    const float u2 = u_in * u_in;
    #pragma unroll 9
    for (int i = 0; i < 9; ++i) {
      const float cu = d_cx[i] * u_in;  // d_cy[i]*0 = 0
      f[i * N + k_in] = d_w[i] * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * u2);  // rho = 1.0
    }
  }

  // Outlet.
  if (nx >= 2) {
    #pragma unroll 9
    for (int i = 0; i < 9; ++i)
      f[i * N + k_out] = f[i * N + k_pre];
  }
}

__global__ static void
probe_kernel(const float * f,
                   float * buf,
                   int nx, int ny,
                   int px, int py,
                   int idx)
{
  const size_t N = size_t(nx) * size_t(ny);
  const size_t k = py * size_t(nx) + px;

  float rho = 0.0f;
  float mx  = 0.0f;
  float my  = 0.0f;

  #pragma unroll 9
  for (int i = 0; i < 9; ++i) {
    const float fi = f[i * N + k];
    rho += fi;
    mx  += d_cx[i] * fi;
    my  += d_cy[i] * fi;
  }

  buf[idx * 2    ] = (rho > 0.0f) ? mx / rho : 0.0f;
  buf[idx * 2 + 1] = (rho > 0.0f) ? my / rho : 0.0f;
}

LBM::LBM(std::size_t nx, std::size_t ny,
         float u_in, float Re,
         float cyl_x, float cyl_y, float cyl_r)
  : nx_(nx), ny_(ny), u_in_(u_in), tau_(0.0f),
    f_    (9 * nx * ny, 0.0f),
    solid_(nx * ny, 0)
{
  // ν = c_s^2 (τ - 1/2) with c_s^2 = 1/3, and Re = u_in * D / ν.
  const float nu = u_in_ * (2.0f * cyl_r) / Re;
  tau_ = 3.0f * nu + 0.5f;

  // No-slip top and bottom walls.
  for (std::size_t x = 0; x < nx_; ++x) {
    solid_[idx(x, 0)]       = 1;
    solid_[idx(x, ny_ - 1)] = 1;
  }
  mark_obstacle(cyl_x, cyl_y, cyl_r);

  const std::size_t N = nx_ * ny_;
  CUDA_CHECK(cudaMalloc(&d_f,     9 * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_ftmp,  9 * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_solid,     N * sizeof(uint8_t)));

  CUDA_CHECK(cudaMemcpy(d_solid, solid_.data(), N * sizeof(uint8_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpyToSymbol(d_cx, LBM::cx, 9 * sizeof(int)));
  CUDA_CHECK(cudaMemcpyToSymbol(d_cy, LBM::cy, 9 * sizeof(int)));
  CUDA_CHECK(cudaMemcpyToSymbol(d_w,  LBM::w,  9 * sizeof(float)));
}

LBM::~LBM()
{
  cudaFree(d_f);
  cudaFree(d_ftmp);
  cudaFree(d_solid);
  if (d_probe_buf) cudaFree(d_probe_buf);
}

void
LBM::set_probe(long px, long py, std::size_t size)
{
  probe_x_   = px;
  probe_y_   = py;
  probe_idx_ = 0;

  cudaFree(d_probe_buf);  // noop if nullptr
  CUDA_CHECK(cudaMalloc(&d_probe_buf, 2 * size * sizeof(float)));
}

void
LBM::add_second_cylinder(float cyl2_x, float cyl2_y, float cyl2_r)
{
  if (cyl2_r <= 0.0f) return;
  mark_obstacle(cyl2_x, cyl2_y, cyl2_r);
  CUDA_CHECK(cudaMemcpy(d_solid, solid_.data(), nx_ * ny_ * sizeof(uint8_t), cudaMemcpyHostToDevice));
}

void
LBM::mark_obstacle(float c_x, float c_y, float r)
{
  const float r2 = r * r;
  for (std::size_t y = 0; y < ny_; ++y) {
    for (std::size_t x = 0; x < nx_; ++x) {
      const float dx = float(x) - c_x;
      const float dy = float(y) - c_y;
      if (dx * dx + dy * dy <= r2) solid_[idx(x, y)] = 1;
    }
  }
}

void
LBM::initialize()
{
    dim3 block(bx_, by_);
    dim3 grid((int(nx_) + bx_ - 1) / bx_, (int(ny_) + by_ - 1) / by_);
    init_kernel<<<grid, block>>>(d_f, d_solid, int(nx_), int(ny_), u_in_);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void
LBM::step()
{
  const int   nx      = int(nx_);
  const int   ny      = int(ny_);
  const float inv_tau = 1.0f / tau_;

  dim3 block(bx_, by_);
  dim3 grid((int(nx_) + bx_ - 1) / bx_, (int(ny_) + by_ - 1) / by_);

  fused_collide_stream_kernel<<<grid, block>>>(d_f, d_ftmp, d_solid, nx, ny, inv_tau);

  const int block2 = 256;
  const int grid2  = (ny + block2 - 1) / block2;
  inlet_outlet_kernel<<<grid2, block2>>>(d_ftmp, d_solid, nx, ny, u_in_);

  std::swap(d_f, d_ftmp);

  // probe
  if (d_probe_buf) {
      probe_kernel<<<1, 1>>>(d_f, d_probe_buf, nx, ny, int(probe_x_), int(probe_y_), int(probe_idx_));
      ++probe_idx_;
  }
}

void
LBM::sync_to_host()
{
    CUDA_CHECK(cudaMemcpy(f_.data(), d_f,
                          9 * nx_ * ny_ * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void
LBM::read_probes(float * host_buf) const
{
    CUDA_CHECK(cudaMemcpy(host_buf, d_probe_buf,
                          2 * probe_idx_ * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

float
LBM::rho(std::size_t x, std::size_t y) const
{
  const std::size_t N = nx_ * ny_;
  float r = 0.0f;
  for (int i = 0; i < Q; ++i) r += f_[i * N + idx(x, y)];
  return r;
}

float
LBM::ux(std::size_t x, std::size_t y) const
{
  const std::size_t N = nx_ * ny_;
  float r = 0.0f, m = 0.0f;
  for (int i = 0; i < Q; ++i) {
    const float fi = f_[i * N + idx(x, y)];
    r += fi;
    m += cx[i] * fi;
  }
  return (r > 0.0f) ? m / r : 0.0f;
}

float
LBM::uy(std::size_t x, std::size_t y) const
{
  const std::size_t N = nx_ * ny_;
  float r = 0.0f, m = 0.0f;
  for (int i = 0; i < Q; ++i) {
    const float fi = f_[i * N + idx(x, y)];
    r += fi;
    m += cy[i] * fi;
  }
  return (r > 0.0f) ? m / r : 0.0f;
}

float
LBM::vorticity(std::size_t x, std::size_t y) const
{
  if (x == 0 || x == nx_ - 1 || y == 0 || y == ny_ - 1) return 0.0f;
  return 0.5f * ((uy(x + 1, y) - uy(x - 1, y)) - (ux(x, y + 1) - ux(x, y - 1)));
}

bool
LBM::is_solid(std::size_t x, std::size_t y) const
{
  return solid_[idx(x, y)] != 0;
}
