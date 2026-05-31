#ifndef LBM_HH
#define LBM_HH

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
 *   f[ i * (nx*ny) + y*nx + x ]   for direction i in [0, 9).
 *
 * Lattice units are used throughout (dx = dt = 1, c = 1, c_s^2 = 1/3).
 */
class LBM
{
public:
  static constexpr int Q = 9;

  static const int    cx [Q];  ///< Discrete velocity x-components.
  static const int    cy [Q];  ///< Discrete velocity y-components.
  static const float  w  [Q];  ///< Equilibrium weights.
  static const int    opp[Q];  ///< Index of the opposite direction.

  /**
   * @param nx       Number of cells along x.
   * @param ny       Number of cells along y.
   * @param u_in     Inlet velocity in lattice units (must be << 1/sqrt(3)).
   * @param Re       Target Reynolds number, based on cylinder diameter.
   * @param cyl_x    Center of the (first) cylinder along x, in cell units.
   * @param cyl_y    Center of the (first) cylinder along y, in cell units.
   * @param cyl_r    Radius of the (first) cylinder, in cell units.
   */
  LBM(std::size_t nx, std::size_t ny,
      float u_in, float Re,
      float cyl_x, float cyl_y, float cyl_r);
  ~LBM();
  LBM           (const LBM &) = delete;
  LBM& operator=(const LBM &) = delete;

  /// Add a second circular obstacle. No-op if r2 <= 0.
  void add_second_cylinder(float cyl2_x, float cyl2_y, float cyl2_r);

  /// Set f to the equilibrium distribution with rho = 1, u = (u_in, 0)
  /// on every fluid cell, and (0, 0) on solid cells.
  void initialize();

  /// Advance the simulation by one time step.
  void step();

  void set_block_size(int bx, int by) { bx_ = bx; by_ = by; }

  // Blocking device to host copy: d_f -> f_.
  void sync_to_host();

  // Allocate a device probe buffer.
  void set_probe(long px, long py, std::size_t capacity);
  void read_probes(float *host_buf) const;

  // Macroscopic accessors (reads from host data).
  float rho      (std::size_t x, std::size_t y) const;
  float ux       (std::size_t x, std::size_t y) const;
  float uy       (std::size_t x, std::size_t y) const;
  float vorticity(std::size_t x, std::size_t y) const;
  bool  is_solid (std::size_t x, std::size_t y) const;

  std::size_t nx()   const { return nx_; }
  std::size_t ny()   const { return ny_; }
  float       tau()  const { return tau_; }
  float       u_in() const { return u_in_; }

private:
  std::size_t idx (std::size_t x, std::size_t y)        const { return y * nx_ + x; }
  std::size_t fidx(int i, std::size_t x, std::size_t y) const { return i * nx_ * ny_ + idx(x, y); }

  void mark_obstacle(float c_x, float c_y, float r);

  std::size_t nx_, ny_;
  float u_in_;
  float tau_;

  // GPU block size.
  int bx_ = -1;
  int by_ = -1;

  // HOST data.
  std::vector<float>   f_;      ///< Current distributions, size 9*nx*ny.
  std::vector<uint8_t> solid_;  ///< 0 = fluid, 1 = solid.  Size nx*ny.
  // DEVICE data.
  float   *d_f     = nullptr;
  float   *d_ftmp  = nullptr;
  uint8_t *d_solid = nullptr;

  // Probe buffer.
  float       *d_probe_buf = nullptr;
  std::size_t  probe_idx_  =  0;  // next write idx in d_probe_buf
  long         probe_x_    = -1;
  long         probe_y_    = -1;
};

#endif // LBM_HH
