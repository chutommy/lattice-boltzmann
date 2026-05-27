#include "lbm.hh"
#include "output.hh"

#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using Args = std::unordered_map<std::string, std::string>;

Args
parse_args(int argc, char ** argv)
{
  Args kv;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto eq = a.find('=');
    if (eq == std::string::npos) {
      std::cerr << "Bad argument '" << a << "' (expected key=value)\n";
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    kv[a.substr(0, eq)] = a.substr(eq + 1);
  }
  return kv;
}

template <typename T>
T
get(const Args & kv, const std::string & key, T def)
{
  auto it = kv.find(key);
  if (it == kv.end()) return def;
  std::istringstream iss(it->second);
  T v; iss >> v;
  return v;
}

std::string
get_string(const Args & kv, const std::string & key, const std::string & def)
{
  auto it = kv.find(key);
  return (it == kv.end()) ? def : it->second;
}

struct Block
{
  std::size_t nx, ny, x_off, y_off;
};

Block
block_info(std::size_t nx, std::size_t ny, const int dims[2], int coord_x, int coord_y)
{
  std::size_t cx = std::size_t(coord_x);
  std::size_t cy = std::size_t(coord_y);
  std::size_t dx = std::size_t(dims[0]);
  std::size_t dy = std::size_t(dims[1]);

  Block b;
  b.nx    =  nx / dx + (cx < nx % dx ? 1 : 0);
  b.ny    =  ny / dy + (cy < ny % dy ? 1 : 0);
  b.x_off = (nx / dx) * cx + std::min(cx, nx % dx);
  b.y_off = (ny / dy) * cy + std::min(cy, ny % dy);
  return b;
}

int
rank_at(MPI_Comm comm_cart, const int dims[2], int coord_x, int coord_y)
{
  if (coord_x < 0 || coord_x >= dims[0] ||
      coord_y < 0 || coord_y >= dims[1]) return MPI_PROC_NULL;
  int co[2] = {coord_x, coord_y};
  int r;
  MPI_Cart_rank(comm_cart, co, &r);
  return r;
}

}  // namespace

int
main(int argc, char ** argv)
{
  int rank, size;
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  const Args kv = parse_args(argc, argv);

  // Grid + physics.
  const std::size_t nx    = get<std::size_t>(kv, "nx",    800);
  const std::size_t ny    = get<std::size_t>(kv, "ny",    400);
  const double      Re    = get<double>     (kv, "re",    100.0);
  const double      u_in  = get<double>     (kv, "u_in",  0.05);
  const std::size_t steps = get<std::size_t>(kv, "steps", 60000);

  // Cylinder geometry. Defaults: at (nx/4, ny/2) with radius ny/40
  // (i.e. cylinder diameter = ny/20, ~5% blockage). At Re = 100 this
  // setup reproduces the classical Strouhal number St ~ 0.16.
  const double cx0 = get<double>(kv, "cyl_x", double(nx) * 0.25);
  const double cy0 = get<double>(kv, "cyl_y", double(ny) * 0.50);
  const double cr0 = get<double>(kv, "cyl_r", double(ny) * 0.025);

  // Optional second cylinder. Disabled if cyl2_r <= 0.
  const double cx1 = get<double>(kv, "cyl2_x", -1.0);
  const double cy1 = get<double>(kv, "cyl2_y", -1.0);
  const double cr1 = get<double>(kv, "cyl2_r", -1.0);

  // Output.
  const std::size_t every     = get<std::size_t>(kv, "every", 500);
  const std::string out_pref  = get_string(kv, "out", "out/lbm");
  const std::string probe_csv = get_string(kv, "probe", "probe.csv");

  // Probe location: about 4 diameters downstream, on the cylinder centerline.
  // probe_x=-1 or probe_y=-1 disables it.
  const long px = get<long>(kv, "probe_x", long(cx0 + 8.0 * cr0));
  const long py = get<long>(kv, "probe_y", long(cy0));
  const bool probe_enabled = (px >= 0 && py >= 0);

  // 2D Cartesian topology
  // Each rank owns a rectangular block of the global grid.
  // - rank cy=0 owns the BOTTOM strip
  // - rank cx=0 owns the LEFT   strip
  //
  //               cy = dy-1  +----+----+----+----+
  //                          |    |    |    |    |
  //                          +----+----+----+----+
  //               cy         |    | me |    |    |
  //                          +----+----+----+----+
  //                          |    |    |    |    |
  //               cy = 0     +----+----+----+----+
  //                         cx = 0  cx          cx = dx-1
  //
  // dx/dy = number of processes along x/y
  //
  int dims[2] = {0, 0};
  int periods[2] = {0, 0};
  MPI_Dims_create(size, 2, dims);
  MPI_Comm comm_cart;
  MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &comm_cart);

  // reorder=1 above renumbers ranks, need to refresh
  MPI_Comm_rank(comm_cart, &rank);

  int my_coords[2];
  MPI_Cart_coords(comm_cart, rank, 2, my_coords);

  const Block me = block_info(nx, ny, dims, my_coords[0], my_coords[1]);
  if (me.nx < 2 && me.x_off + me.nx == nx) {
    if (rank == 0) std::cerr << "outlet rank has <2 columns\n";
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  int neigh[8];
  neigh[LBM::S]  = rank_at(comm_cart, dims, my_coords[0],     my_coords[1] - 1);
  neigh[LBM::N]  = rank_at(comm_cart, dims, my_coords[0],     my_coords[1] + 1);
  neigh[LBM::W]  = rank_at(comm_cart, dims, my_coords[0] - 1, my_coords[1]);
  neigh[LBM::E]  = rank_at(comm_cart, dims, my_coords[0] + 1, my_coords[1]);
  neigh[LBM::SW] = rank_at(comm_cart, dims, my_coords[0] - 1, my_coords[1] - 1);
  neigh[LBM::SE] = rank_at(comm_cart, dims, my_coords[0] + 1, my_coords[1] - 1);
  neigh[LBM::NW] = rank_at(comm_cart, dims, my_coords[0] - 1, my_coords[1] + 1);
  neigh[LBM::NE] = rank_at(comm_cart, dims, my_coords[0] + 1, my_coords[1] + 1);

  // Solver setup.
  LBM solver(me.nx, me.ny, nx, ny, me.x_off, me.y_off,
             u_in, Re, cx0, cy0, cr0);
  if (cr1 > 0.0) solver.add_second_cylinder(cx1, cy1, cr1);
  solver.initialize();
  solver.init_sync(comm_cart, neigh);

  if (rank == 0) {
    std::cout << "LBM 2D D2Q9 BGK MPI " << size << " rank(s)"
              << ", decomposition " << dims[0] << " x " << dims[1] << "\n"
              << "  grid          : " << nx << " x " << ny << "\n"
              << "  Re            : " << Re << "\n"
              << "  u_in          : " << u_in << "\n"
              << "  tau           : " << solver.tau() << "\n"
              << "  cylinder      : (" << cx0 << ", " << cy0
              << "), r = " << cr0 << "\n";
    if (cr1 > 0.0)
      std::cout << "  cylinder #2   : (" << cx1 << ", " << cy1
                << "), r = " << cr1 << "\n";
    std::cout << "  steps         : " << steps << "\n"
              << "  output every  : " << every << " (0 = off)\n"
              << "  output prefix : " << out_pref << "\n"
              << "  probe at      : (" << px << ", " << py << ")"
              << (probe_enabled ? "" : " [disabled]") << "\n"
              << "  probe csv     : " << probe_csv << "\n";
  }

  std::ofstream probe;
  if (rank == 0 && probe_enabled) {
    probe.open(probe_csv);
    probe << "step,ux,uy\n";
  }

  // Find rank that owns the probe.
  int probe_owner = -1;
  if (probe_enabled) {
    for (int r = 0; r < size; ++r) {
      int rc[2];
      MPI_Cart_coords(comm_cart, r, 2, rc);
      const Block b = block_info(nx, ny, dims, rc[0], rc[1]);
      if (std::size_t(px) >= b.x_off && std::size_t(px) < b.x_off + b.nx &&
          std::size_t(py) >= b.y_off && std::size_t(py) < b.y_off + b.ny) {
        probe_owner = r;
        break;
      }
    }
  }

  MPI_Barrier(comm_cart);
  const double t0 = MPI_Wtime();

  // Main loop.
  for (std::size_t step = 1; step <= steps; ++step) {
    solver.step();

    // Probe: point-to-point send from owner to rank 0.
    if (probe_enabled) {
      double probe_vals[2] = {};
      if (rank == probe_owner) {
        const std::size_t local_px = std::size_t(px) - me.x_off;
        const std::size_t local_py = std::size_t(py) - me.y_off;
        probe_vals[0] = solver.ux(local_px, local_py);
        probe_vals[1] = solver.uy(local_px, local_py);
        if (probe_owner != 0) MPI_Send(probe_vals, 2, MPI_DOUBLE, 0, 0, comm_cart);
      }
      if (rank == 0) {
        if (probe_owner != 0) MPI_Recv(probe_vals, 2, MPI_DOUBLE, probe_owner, 0, comm_cart, MPI_STATUS_IGNORE);
        probe << step << ',' << probe_vals[0] << ',' << probe_vals[1] << '\n';
      }
    }
  }

  // Timing: max time across ranks.
  double max_dt, local_dt = MPI_Wtime() - t0;
  MPI_Reduce(&local_dt, &max_dt, 1, MPI_DOUBLE, MPI_MAX, 0, comm_cart);
  if (rank == 0) {
    const double mlups = double(nx) * double(ny) * double(steps) / max_dt / 1.0e6;
    std::cout << "Wall time : " << max_dt << " s\n"
              << "MLUPS     : " << mlups  << "\n";
  }

  solver.finalize();

  MPI_Comm_free(&comm_cart);
  MPI_Finalize();

  return 0;
}
