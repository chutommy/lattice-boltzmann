#ifndef LBM_HH
#define LBM_HH

#include <mpi.h>
#include <cstddef>
#include <cstdint>
#include <vector>

/**
 * @brief 2D Lattice Boltzmann solver, D2Q9 lattice with BGK collision.
 *
 * The solver simulates incompressible flow past one (or two) circular
 * cylinders inside a rectangular channel with no-slip top and bottom walls.
 * The inlet (x = 0) prescribes a uniform horizontal velocity; the outlet
 * (x = nx - 1) is a simple zero-gradient copy from the column to its left.
 *
 * Distributions are stored in structure-of-arrays layout:
 *   f_[ i * (nx_+2)*(ny_+2) + (y+1)*(nx_+2) + (x+1) ]   for direction i in [0, 9).
 *
 * Lattice units are used throughout (dx = dt = 1, c = 1, c_s^2 = 1/3).
 *
 * Parallelization layout (2-D Cartesian decomposition along x and y):
 *
 *   The global nx*ny grid is split into rectangular blocks, one per rank.
 *   Each rank owns nx_*ny_ cells, surrounded by a 1-cell pad on every
 *   side, including the 4 corner cells:
 *
 *                  +----+-----------+----+
 *       y = ny_  > | NW |     N     | NE |
 *                  +----+-----------+----+
 *                  |    |           |    |
 *       y in       | W  |   owned   | E  |
 *     [0, ny_-1]   |    |   cells   |    |
 *                  |    |           |    |
 *                  +----+-----------+----+
 *        y = -1  > | SW |     S     | SE |
 *                  +----+-----------+----+
 *                    ^                ^
 *                    x = -1           x = nx_
 *
 *   Only the D2Q9 components that cross each boundary are exchanged:
 *     N  (dirs 2, 5, 6):  send y = ny_ - 1    -> recv into y = -1
 *     S  (dirs 4, 7, 8):  send y = 0          -> recv into y = ny_
 *     E  (dirs 1, 5, 8):  send x = nx_ - 1    -> recv into x = -1
 *     W  (dirs 3, 6, 7):  send x = 0          -> recv into x = nx_
 *     NE (dir  5      ):  send (nx_-1, ny_-1) -> recv into (-1,   -1)
 *     NW (dir  6      ):  send (0,     ny_-1) -> recv into (nx_,  -1)
 *     SE (dir  8      ):  send (nx_-1, 0    ) -> recv into (-1,   ny_)
 *     SW (dir  7      ):  send (0,     0    ) -> recv into (nx_,  ny_)
 *
 *   Communication is overlapped with interior compute:
 *     post pads -> stream interior -> wait -> stream boundary.
 */
class LBM
{
public:
  static constexpr int Q = 9;

  static const int    cx[Q];   ///< Discrete velocity x-components.
  static const int    cy[Q];   ///< Discrete velocity y-components.
  static const double w[Q];    ///< Equilibrium weights.
  static const int    opp[Q];  ///< Index of the opposite direction.

  enum Neigh { S  = 0, N  = 1, W  = 2, E  = 3,
               SW = 4, SE = 5, NW = 6, NE = 7 };

  /**
   * @param nx        Number of cells owned along x.
   * @param ny        Number of cells owned along y.
   * @param global_nx Total columns in the global grid.
   * @param global_ny Total rows    in the global grid.
   * @param x_offset  Global x-index of this rank's first owned column.
   * @param y_offset  Global y-index of this rank's first owned row.
   * @param u_in      Inlet velocity in lattice units (must be << 1/sqrt(3)).
   * @param Re        Target Reynolds number, based on cylinder diameter.
   * @param cyl_x     Center of the (first) cylinder along x, in global cell units.
   * @param cyl_y     Center of the (first) cylinder along y, in global cell units.
   * @param cyl_r     Radius of the (first) cylinder, in cell units.
   */
  LBM(std::size_t nx, std::size_t ny,
      std::size_t global_nx, std::size_t global_ny,
      std::size_t x_offset,  std::size_t y_offset,
      double u_in, double Re,
      double cyl_x, double cyl_y, double cyl_r);

  ~LBM() = default;

  void finalize();

  /// Add a second circular obstacle. No-op if r2 <= 0.
  void add_second_cylinder(double cyl2_x, double cyl2_y, double cyl2_r);

  /// Set f to the equilibrium distribution with rho = 1, u = (u_in, 0)
  /// on every fluid cell, and (0, 0) on solid cells.
  void initialize();

  /// Create persistent MPI send/recv requests.
  void init_sync(MPI_Comm comm, const int neigh[8]);

  /// Advance the simulation by one time step.
  void step();

  // Macroscopic accessors.
  double rho      (std::size_t x, std::size_t y) const;
  double ux       (std::size_t x, std::size_t y) const;
  double uy       (std::size_t x, std::size_t y) const;
  double vorticity(std::size_t x, std::size_t y) const;
  bool   is_solid (std::size_t x, std::size_t y) const;

  std::size_t nx()        const { return nx_; }
  std::size_t ny()        const { return ny_; }
  std::size_t global_nx() const { return global_nx_; }
  std::size_t global_ny() const { return global_ny_; }
  std::size_t x_offset()  const { return x_offset_; }
  std::size_t y_offset()  const { return y_offset_; }
  double      tau()       const { return tau_; }
  double      u_in()      const { return u_in_; }

private:
  // OWNED CELLS:  x in [ 0, nx_-1],  y in [ 0, ny_-1].
  // PAD   CELLS:  x in {-1, nx_  },  y in {-1, ny_  }.
  std::size_t idx (       long x, long y) const { return std::size_t      ( y  + 1) * (nx_ + 2) + std::size_t(x + 1); }
  std::size_t fidx(int i, long x, long y) const { return std::size_t(i) * (ny_ + 2) * (nx_ + 2) + idx(x, y); }

  void mark_obstacle (double c_x, double c_y, double r);

  void collide_and_bounce_back ();
  void post_sync_paddings      ();
  void wait_sync_paddings      ();
  void stream_interior         ();
  void stream_boundary         ();
  void stream_cell             (long x, long y);
  void apply_inlet             ();
  void apply_outlet            ();

  std::size_t nx_, ny_;
  std::size_t global_nx_, global_ny_;
  std::size_t x_offset_, y_offset_;
  double u_in_;
  double tau_;

  std::vector<double>   f_;     ///< Current distributions, size 9 * (nx_+2) * (ny_+2).
  std::vector<double>   ftmp_;  ///< Scratch buffer for streaming.
  std::vector<uint8_t> solid_;  ///< 0 = fluid, 1 = solid, size (nx_+2) * (ny_+2).

  // MPI requests index.
  //   [0..7]  : recv from {S, N, W, E, SW, SE, NW, NE}
  //   [8..15] : send to   {S, N, W, E, SW, SE, NW, NE}
  MPI_Request        sync_reqs_[16];

  // Edge buffers.
  std::vector<double> buf_n_send_, buf_n_recv_;   ///< N-going edge
  std::vector<double> buf_s_send_, buf_s_recv_;   ///< S-going edge
  std::vector<double> buf_e_send_, buf_e_recv_;   ///< E-going edge
  std::vector<double> buf_w_send_, buf_w_recv_;   ///< W-going edge

  // Corner buffers.
  double send_corner_[4] = {};
  double recv_corner_[4] = {};
  // Indexed by: {NE, NW, SE, SW} in send,
  //             {SW, SE, NW, NE} in recv.
};

#endif  // LBM_HH
