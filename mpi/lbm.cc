#include "lbm.hh"

#include <algorithm>

// D2Q9 lattice constants. Indexing convention used throughout:
//   0: rest
//   1: E            5: NE
//   2: N            6: NW
//   3: W            7: SW
//   4: S            8: SE
const int LBM::cx[9] = { 0,  1,  0, -1,  0,  1, -1, -1,  1};
const int LBM::cy[9] = { 0,  0,  1,  0, -1,  1,  1, -1, -1};

const double LBM::w[9] = {
  4.0 / 9.0,
  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,
  1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0
};

const int LBM::opp[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};

LBM::LBM(std::size_t nx, std::size_t ny,
         std::size_t global_nx, std::size_t global_ny,
         std::size_t x_offset,  std::size_t y_offset,
         double u_in, double Re,
         double cyl_x, double cyl_y, double cyl_r)
  : nx_(nx), ny_(ny),
    global_nx_(global_nx), global_ny_(global_ny),
    x_offset_(x_offset),   y_offset_(y_offset),
    u_in_(u_in), tau_(0.0),
    f_    (9 * (nx + 2) * (ny + 2), 0.0),
    ftmp_ (9 * (nx + 2) * (ny + 2), 0.0),
    solid_(    (nx + 2) * (ny + 2), 0  ),
    buf_n_send_(3 * nx_, 0.0), buf_n_recv_(3 * nx_, 0.0),
    buf_s_send_(3 * nx_, 0.0), buf_s_recv_(3 * nx_, 0.0),
    buf_e_send_(3 * ny_, 0.0), buf_e_recv_(3 * ny_, 0.0),
    buf_w_send_(3 * ny_, 0.0), buf_w_recv_(3 * ny_, 0.0)
{
  // nu = c_s^2 (tau - 1/2) with c_s^2 = 1/3, and Re = u_in * D / nu.
  const double nu = u_in_ * (2.0 * cyl_r) / Re;
  tau_ = 3.0 * nu + 0.5;

  // No-slip bottom wall.
  if (y_offset_ == 0)
    for (std::size_t x = 0; x < nx_; ++x)
      solid_[idx(long(x), 0L)] = 1;

  // No-slip top wall.
  if (y_offset_ + ny_ == global_ny_)
    for (std::size_t x = 0; x < nx_; ++x)
      solid_[idx(long(x), long(ny_) - 1)] = 1;

  mark_obstacle(cyl_x - double(x_offset_), cyl_y - double(y_offset_), cyl_r);
}

void
LBM::finalize()
{
  for (int i = 0; i < 16; ++i)
    if (sync_reqs_[i] != MPI_REQUEST_NULL)
      MPI_Request_free(&sync_reqs_[i]);
}

void
LBM::init_sync(MPI_Comm comm, const int neigh[8])
{
  MPI_Send_init(buf_n_send_.data(), int(3 * nx_),  MPI_DOUBLE, neigh[N],  0, comm, &sync_reqs_[ 8]);
  MPI_Send_init(buf_s_send_.data(), int(3 * nx_),  MPI_DOUBLE, neigh[S],  1, comm, &sync_reqs_[ 9]);
  MPI_Send_init(buf_e_send_.data(), int(3 * ny_),  MPI_DOUBLE, neigh[E],  2, comm, &sync_reqs_[10]);
  MPI_Send_init(buf_w_send_.data(), int(3 * ny_),  MPI_DOUBLE, neigh[W],  3, comm, &sync_reqs_[11]);
  MPI_Send_init(&send_corner_[0], 1, MPI_DOUBLE, neigh[NE], 4, comm, &sync_reqs_[12]);
  MPI_Send_init(&send_corner_[1], 1, MPI_DOUBLE, neigh[NW], 5, comm, &sync_reqs_[13]);
  MPI_Send_init(&send_corner_[2], 1, MPI_DOUBLE, neigh[SE], 6, comm, &sync_reqs_[14]);
  MPI_Send_init(&send_corner_[3], 1, MPI_DOUBLE, neigh[SW], 7, comm, &sync_reqs_[15]);

  MPI_Recv_init(buf_n_recv_.data(), int(3 * nx_),  MPI_DOUBLE, neigh[S],  0, comm, &sync_reqs_[ 0]);
  MPI_Recv_init(buf_s_recv_.data(), int(3 * nx_),  MPI_DOUBLE, neigh[N],  1, comm, &sync_reqs_[ 1]);
  MPI_Recv_init(buf_e_recv_.data(), int(3 * ny_),  MPI_DOUBLE, neigh[W],  2, comm, &sync_reqs_[ 2]);
  MPI_Recv_init(buf_w_recv_.data(), int(3 * ny_),  MPI_DOUBLE, neigh[E],  3, comm, &sync_reqs_[ 3]);
  MPI_Recv_init(&recv_corner_[0], 1, MPI_DOUBLE, neigh[SW], 4, comm, &sync_reqs_[ 4]);
  MPI_Recv_init(&recv_corner_[1], 1, MPI_DOUBLE, neigh[SE], 5, comm, &sync_reqs_[ 5]);
  MPI_Recv_init(&recv_corner_[2], 1, MPI_DOUBLE, neigh[NW], 6, comm, &sync_reqs_[ 6]);
  MPI_Recv_init(&recv_corner_[3], 1, MPI_DOUBLE, neigh[NE], 7, comm, &sync_reqs_[ 7]);
}

void
LBM::add_second_cylinder(double cyl2_x, double cyl2_y, double cyl2_r)
{
  if (cyl2_r > 0.0) mark_obstacle(cyl2_x - double(x_offset_), cyl2_y - double(y_offset_), cyl2_r);
}

void
LBM::mark_obstacle(double c_x, double c_y, double r)
{
  const double r2 = r * r;
  for (long y = 0; y < long(ny_); ++y) {
    for (long x = 0; x < long(nx_); ++x) {
      const double dx = double(x) - c_x;
      const double dy = double(y) - c_y;
      if (dx * dx + dy * dy <= r2) solid_[idx(x, y)] = 1;
    }
  }
}

void
LBM::initialize()
{
  for (long y = 0; y < long(ny_); ++y) {
    for (long x = 0; x < long(nx_); ++x) {
      const double rho = 1.0;
      const double ux  = solid_[idx(x, y)] ? 0.0 : u_in_;
      const double uy  = 0.0;
      const double u2  = ux * ux + uy * uy;
      for (int i = 0; i < Q; ++i) {
        const double cu  = cx[i] * ux + cy[i] * uy;
        const double feq = w[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
        f_[fidx(i, x, y)] = feq;
      }
    }
  }
}

void
LBM::step()
{
  collide_and_bounce_back();

  // 1. Non-blocking 8-neighbour padding exchange.
  // 2. Stream interior (in parallel).
  // 3. Wait for padding-exchange to finish.
  // 4. Stream boundary rows/columns.
  post_sync_paddings();
  stream_interior();
  wait_sync_paddings();
  stream_boundary();

  apply_inlet();
  apply_outlet();
}

void
LBM::collide_and_bounce_back()
{
  const std::size_t N = (nx_ + 2) * (ny_ + 2);
  const double inv_tau = 1.0 / tau_;

  // tell compiler these ptrs are not aliased
  double * __restrict__ f = f_.data();
  const uint8_t * __restrict__ solid = solid_.data();

  for (std::size_t y = 0; y < ny_; ++y) {
    for (std::size_t x = 0; x < nx_; ++x) {
      const std::size_t k = (y + 1) * (nx_ + 2) + (x + 1);

      double fi[Q];
      double rho = 0.0, mx = 0.0, my = 0.0;
      for (int i = 0; i < Q; ++i) {
        fi[i] = f[i * N + k];
        rho += fi[i];
        mx  += cx[i] * fi[i];
        my  += cy[i] * fi[i];
      }
      double ux = 0.0, uy = 0.0;
      if (rho > 0.0) {
        const double inv_rho = 1.0 / rho;
        ux = mx * inv_rho;
        uy = my * inv_rho;
      }
      const double u2 = ux * ux + uy * uy;

      for (int i = 0; i < Q; ++i) {
        const double cu  = cx[i] * ux + cy[i] * uy;
        const double feq = w[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
        f[i * N + k] += -inv_tau * (fi[i] - feq);
      }

      if (solid[k]) {
        // Fullway bounce-back: in solid cells, swap each pair of opposite directions.
        std::swap(f[1 * N + k], f[3 * N + k]);
        std::swap(f[2 * N + k], f[4 * N + k]);
        std::swap(f[5 * N + k], f[7 * N + k]);
        std::swap(f[6 * N + k], f[8 * N + k]);
      }
    }
  }
}

void
LBM::post_sync_paddings()
{
  // PACK EDGES

  // N edge
  std::copy_n(&f_[fidx(2, 0L, long(ny_) - 1)], nx_, &buf_n_send_[0 * nx_]);
  std::copy_n(&f_[fidx(5, 0L, long(ny_) - 1)], nx_, &buf_n_send_[1 * nx_]);
  std::copy_n(&f_[fidx(6, 0L, long(ny_) - 1)], nx_, &buf_n_send_[2 * nx_]);
  // S edge
  std::copy_n(&f_[fidx(4, 0L, 0L)], nx_, &buf_s_send_[0 * nx_]);
  std::copy_n(&f_[fidx(7, 0L, 0L)], nx_, &buf_s_send_[1 * nx_]);
  std::copy_n(&f_[fidx(8, 0L, 0L)], nx_, &buf_s_send_[2 * nx_]);
  for (std::size_t y = 0; y < ny_; ++y) {
    // E edge
    buf_e_send_[0 * ny_ + y] = f_[fidx(1, long(nx_) - 1, long(y))];
    buf_e_send_[1 * ny_ + y] = f_[fidx(5, long(nx_) - 1, long(y))];
    buf_e_send_[2 * ny_ + y] = f_[fidx(8, long(nx_) - 1, long(y))];
    // W edge
    buf_w_send_[0 * ny_ + y] = f_[fidx(3, 0L, long(y))];
    buf_w_send_[1 * ny_ + y] = f_[fidx(6, 0L, long(y))];
    buf_w_send_[2 * ny_ + y] = f_[fidx(7, 0L, long(y))];
  }

  // PACK CORNERS
  send_corner_[0] = f_[fidx(5, long(nx_) - 1, long(ny_) - 1)];  // NE
  send_corner_[1] = f_[fidx(6, 0L,            long(ny_) - 1)];  // NW
  send_corner_[2] = f_[fidx(8, long(nx_) - 1, 0L           )];  // SE
  send_corner_[3] = f_[fidx(7, 0L,            0L           )];  // SW

  MPI_Startall(16, sync_reqs_);
}

void
LBM::wait_sync_paddings()
{
  MPI_Waitall(16, sync_reqs_, MPI_STATUSES_IGNORE);

  // UNPACK EDGES

  // N edge
  std::copy_n(&buf_n_recv_[0 * nx_], nx_, &f_[fidx(2, 0L, -1L)]);
  std::copy_n(&buf_n_recv_[1 * nx_], nx_, &f_[fidx(5, 0L, -1L)]);
  std::copy_n(&buf_n_recv_[2 * nx_], nx_, &f_[fidx(6, 0L, -1L)]);
  // S edge
  std::copy_n(&buf_s_recv_[0 * nx_], nx_, &f_[fidx(4, 0L, long(ny_))]);
  std::copy_n(&buf_s_recv_[1 * nx_], nx_, &f_[fidx(7, 0L, long(ny_))]);
  std::copy_n(&buf_s_recv_[2 * nx_], nx_, &f_[fidx(8, 0L, long(ny_))]);
  for (std::size_t y = 0; y < ny_; ++y) {
    // E edge
    f_[fidx(1, -1L, long(y))] = buf_e_recv_[0 * ny_ + y];
    f_[fidx(5, -1L, long(y))] = buf_e_recv_[1 * ny_ + y];
    f_[fidx(8, -1L, long(y))] = buf_e_recv_[2 * ny_ + y];
    // W edge
    f_[fidx(3, long(nx_), long(y))] = buf_w_recv_[0 * ny_ + y];
    f_[fidx(6, long(nx_), long(y))] = buf_w_recv_[1 * ny_ + y];
    f_[fidx(7, long(nx_), long(y))] = buf_w_recv_[2 * ny_ + y];
  }

  // UNPACK CORNERS
  f_[fidx(5, -1L,        -1L        )] = recv_corner_[0];  // from SW
  f_[fidx(6,  long(nx_), -1L        )] = recv_corner_[1];  // from SE
  f_[fidx(8, -1L,         long(ny_) )] = recv_corner_[2];  // from NW
  f_[fidx(7,  long(nx_),  long(ny_) )] = recv_corner_[3];  // from NE
}

void
LBM::stream_interior()
{
  const std::size_t N = (nx_ + 2) * (ny_ + 2);
  double * __restrict__ f = f_.data();
  double * __restrict__ ftmp = ftmp_.data();

  // interior (x, y) in [1, nx_-2] x [1, ny_-2]
  //   c_i stays inside [0, nx_-1] x [0, ny_-1] for all i
  //
  for (int i = 0; i < Q; ++i) {
    for (long y = 1; y < long(ny_) - 1; ++y) {
      for (long x = 1; x < long(nx_) - 1; ++x) {
        const long sx = x - cx[i];
        const long sy = y - cy[i];
        ftmp[i * N + idx(x, y)] = f[i * N + idx(sx, sy)];
      }
    }
  }
}

void
LBM::stream_cell(long x, long y)
{
  const std::size_t N = (nx_ + 2) * (ny_ + 2);
  double * __restrict__ f = f_.data();
  double * __restrict__ ftmp = ftmp_.data();

  for (int i = 0; i < Q; ++i) {
    const long sx   = x - cx[i];
    const long sy   = y - cy[i];
    const long sx_g = x - cx[i] + long(x_offset_);
    const long sy_g = y - cy[i] + long(y_offset_);
    if (sx_g >= 0 && sx_g < long(global_nx_) &&
        sy_g >= 0 && sy_g < long(global_ny_)) {
      ftmp[i * N + idx(x, y)] = f[i * N + idx(sx, sy)];
    } else {
      ftmp[i * N + idx(x, y)] = f[i * N + idx(x, y)];
    }
  }
}

void
LBM::stream_boundary()
{
  for (long x = 0; x < long(nx_); ++x) {
    stream_cell(x,            0L);            // bottom row
    stream_cell(x, long(ny_) - 1);            // top row
  }
  for (long y = 1; y < long(ny_) - 1; ++y) {
    stream_cell(0L,            y);            // left column
    stream_cell(long(nx_) - 1, y);            // right column
  }
  f_.swap(ftmp_);
}

void
LBM::apply_inlet()
{
  // Reset the inlet column to the equilibrium distribution corresponding
  // to a prescribed uniform velocity (u_in, 0) and unit density. Simple,
  // stable, and accurate enough for moderate Reynolds numbers.
  // Only ranks owning the global x=0.
  if (x_offset_ != 0) return;

  const long x = 0;
  for (long y = 0; y < long(ny_); ++y) {
    if (solid_[idx(x, y)]) continue;
    const double rho = 1.0;
    const double ux  = u_in_;
    const double uy  = 0.0;
    const double u2  = ux * ux + uy * uy;
    for (int i = 0; i < Q; ++i) {
      const double cu  = cx[i] * ux + cy[i] * uy;
      f_[fidx(i, x, y)] = w[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
    }
  }
}

void
LBM::apply_outlet()
{
  // Zero-gradient outlet: copy the second-to-last column into the last.
  // Only ranks owning the global x=nx-1.
  if (x_offset_ + nx_ != global_nx_) return;
  if (nx_ < 2) return;

  const long x  = long(nx_) - 1;
  const long xs = long(nx_) - 2;
  for (long y = 0; y < long(ny_); ++y) {
    for (int i = 0; i < Q; ++i) {
      f_[fidx(i, x, y)] = f_[fidx(i, xs, y)];
    }
  }
}

double
LBM::rho(std::size_t x, std::size_t y) const
{
  double r = 0.0;
  for (int i = 0; i < Q; ++i) r += f_[fidx(i, long(x), long(y))];
  return r;
}

double
LBM::ux(std::size_t x, std::size_t y) const
{
  double r = 0.0, m = 0.0;
  for (int i = 0; i < Q; ++i) {
    const double fi = f_[fidx(i, long(x), long(y))];
    r += fi;
    m += cx[i] * fi;
  }
  return (r > 0.0) ? m / r : 0.0;
}

double
LBM::uy(std::size_t x, std::size_t y) const
{
  double r = 0.0, m = 0.0;
  for (int i = 0; i < Q; ++i) {
    const double fi = f_[fidx(i, long(x), long(y))];
    r += fi;
    m += cy[i] * fi;
  }
  return (r > 0.0) ? m / r : 0.0;
}

double
LBM::vorticity(std::size_t x, std::size_t y) const
{
  if (x == 0 || x == nx_ - 1 || y == 0 || y == ny_ - 1) return 0.0;
  return 0.5 * ((uy(x + 1, y) - uy(x - 1, y)) - (ux(x, y + 1) - ux(x, y - 1)));
}

bool
LBM::is_solid(std::size_t x, std::size_t y) const
{
  return solid_[idx(long(x), long(y))] != 0;
}
