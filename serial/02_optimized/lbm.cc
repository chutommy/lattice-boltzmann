#include "lbm.hh"

#include <algorithm>

// D2Q9 lattice constants. Indexing convention used throughout:
//   0: rest         5: NE
//   1: E            6: NW
//   2: N            7: SW
//   3: W            8: SE
//   4: S
const int LBM::cx[9] = { 0,  1,  0, -1,  0,  1, -1, -1,  1};
const int LBM::cy[9] = { 0,  0,  1,  0, -1,  1,  1, -1, -1};

const double LBM::w[9] = {
  4.0 / 9.0,
  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,
  1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0
};

const int LBM::opp[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};

LBM::LBM(std::size_t nx, std::size_t ny,
         double u_in, double Re,
         double cyl_x, double cyl_y, double cyl_r)
  : nx_(nx), ny_(ny), u_in_(u_in), tau_(0.0),
    f_   (9 * nx * ny, 0.0),
    ftmp_(9 * nx * ny, 0.0),
    solid_(nx * ny, 0)
{
  // nu = c_s^2 (tau - 1/2) with c_s^2 = 1/3, and Re = u_in * D / nu.
  const double nu = u_in_ * (2.0 * cyl_r) / Re;
  tau_ = 3.0 * nu + 0.5;

  // No-slip top and bottom walls.
  for (std::size_t x = 0; x < nx_; ++x) {
    solid_[idx(x, 0)]        = 1;
    solid_[idx(x, ny_ - 1)]  = 1;
  }
  mark_obstacle(cyl_x, cyl_y, cyl_r);
}

void
LBM::add_second_cylinder(double cyl2_x, double cyl2_y, double cyl2_r)
{
  if (cyl2_r > 0.0) mark_obstacle(cyl2_x, cyl2_y, cyl2_r);
}

void
LBM::mark_obstacle(double c_x, double c_y, double r)
{
  const double r2 = r * r;
  for (std::size_t y = 0; y < ny_; ++y) {
    for (std::size_t x = 0; x < nx_; ++x) {
      const double dx = double(x) - c_x;
      const double dy = double(y) - c_y;
      if (dx * dx + dy * dy <= r2) solid_[idx(x, y)] = 1;
    }
  }
}

void
LBM::initialize()
{
  for (std::size_t y = 0; y < ny_; ++y) {
    for (std::size_t x = 0; x < nx_; ++x) {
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
  stream();
  apply_inlet();
  apply_outlet();
}

void
LBM::collide_and_bounce_back()
{
  const std::size_t N = nx_ * ny_;
  const double inv_tau = 1.0 / tau_;

  double * __restrict__ f = f_.data();
  const uint8_t * __restrict__ solid = solid_.data();

  for (std::size_t k = 0; k < N; ++k) {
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

void
LBM::stream()
{
  // Pull-style streaming: ftmp[i, x, y] = f[i, x - cx[i], y - cy[i]].
  // Interior cells always pull from in-bounds, so we separate the
  // branchless interior pass from perimeter pass.
  const std::size_t N = nx_ * ny_;

  double * __restrict__ f = f_.data();
  double * __restrict__ ftmp = ftmp_.data();

  if (nx_ >= 3 && ny_ >= 3) {
    for (int i = 0; i < Q; ++i) {
      for (std::size_t y = 1; y < ny_ - 1; ++y) {
        for (std::size_t x = 1; x < nx_ - 1; ++x) {
          const std::size_t sx = x - cx[i];
          const std::size_t sy = y - cy[i];
          ftmp[i * N + idx(x, y)] = f[i * N + idx(sx, sy)];
        }
      }
    }
  }

  for (int i = 0; i < Q; ++i) {
    for (std::size_t x = 0; x < nx_; ++x) {
                    stream_perim_cell(i, x, 0);
      if (ny_ >= 2) stream_perim_cell(i, x, ny_ - 1);
    }
    for (std::size_t y = 1; y + 1 < ny_; ++y) {
                    stream_perim_cell(i, 0, y);
      if (nx_ >= 2) stream_perim_cell(i, nx_ - 1, y);
    }
  }
  f_.swap(ftmp_);
}

void
LBM::stream_perim_cell(int i, std::size_t x, std::size_t y)
{
  const std::size_t N = nx_ * ny_;
  double * __restrict__ f = f_.data();
  double * __restrict__ ftmp = ftmp_.data();

  const long sx = long(x) - cx[i];
  const long sy = long(y) - cy[i];
  if (sx >= 0 && sx < long(nx_) && sy >= 0 && sy < long(ny_)) {
    ftmp[i * N + idx(x, y)] = f[i * N + idx(std::size_t(sx), std::size_t(sy))];
  } else {
    ftmp[i * N + idx(x, y)] = f[i * N + idx(x, y)];
  }
}

void
LBM::apply_inlet()
{
  // Reset the inlet column to the equilibrium distribution corresponding
  // to a prescribed uniform velocity (u_in, 0) and unit density. Simple,
  // stable, and accurate enough for moderate Reynolds numbers.
  const std::size_t N = nx_ * ny_;
  const std::size_t x = 0;
  for (std::size_t y = 0; y < ny_; ++y) {
    if (solid_[idx(x, y)]) continue;
    const double rho = 1.0;
    const double ux  = u_in_;
    const double uy  = 0.0;
    const double u2  = ux * ux + uy * uy;
    for (int i = 0; i < Q; ++i) {
      const double cu  = cx[i] * ux + cy[i] * uy;
      f_[i * N + idx(x, y)] = w[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
    }
  }
}

void
LBM::apply_outlet()
{
  // Zero-gradient outlet: copy the second-to-last column into the last.
  if (nx_ < 2) return;
  const std::size_t N  = nx_ * ny_;
  const std::size_t x  = nx_ - 1;
  const std::size_t xs = nx_ - 2;
  for (std::size_t y = 0; y < ny_; ++y) {
    for (int i = 0; i < Q; ++i) {
      f_[i * N + idx(x, y)] = f_[i * N + idx(xs, y)];
    }
  }
}

double
LBM::rho(std::size_t x, std::size_t y) const
{
  const std::size_t N = nx_ * ny_;
  double r = 0.0;
  for (int i = 0; i < Q; ++i) r += f_[i * N + idx(x, y)];
  return r;
}

double
LBM::ux(std::size_t x, std::size_t y) const
{
  const std::size_t N = nx_ * ny_;
  double r = 0.0, m = 0.0;
  for (int i = 0; i < Q; ++i) {
    const double fi = f_[i * N + idx(x, y)];
    r += fi;
    m += cx[i] * fi;
  }
  return (r > 0.0) ? m / r : 0.0;
}

double
LBM::uy(std::size_t x, std::size_t y) const
{
  const std::size_t N = nx_ * ny_;
  double r = 0.0, m = 0.0;
  for (int i = 0; i < Q; ++i) {
    const double fi = f_[i * N + idx(x, y)];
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
  return solid_[idx(x, y)] != 0;
}
