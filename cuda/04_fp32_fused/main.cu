#include "lbm.hh"
#include "output.hh"

#include <chrono>
#include <cstdlib>
#include <cuda_runtime.h>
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
      std::exit(1);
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

}  // namespace

int
main(int argc, char ** argv)
{
  const Args kv = parse_args(argc, argv);

  // Grid + physics.
  const std::size_t nx    = get<std::size_t>(kv, "nx",    800);
  const std::size_t ny    = get<std::size_t>(kv, "ny",    400);
  const double      Re    = get<double>     (kv, "re",    100.0);
  const double      u_in  = get<double>     (kv, "u_in",  0.05);
  const std::size_t steps = get<std::size_t>(kv, "steps", 60000);

  // CUDA block dimensions for the hot kernels.
  const int bx = get<int>(kv, "block_x", 64);
  const int by = get<int>(kv, "block_y", 4);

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
  // Pass probe_x=-1 (or probe_y=-1) to disable the probe.
  const long px = get<long>(kv, "probe_x", long(cx0 + 8.0 * cr0));
  const long py = get<long>(kv, "probe_y", long(cy0));
  const bool probe_enabled = (px >= 0 && py >= 0);

  LBM solver(nx, ny, u_in, Re, cx0, cy0, cr0);
  if (cr1 > 0.0) solver.add_second_cylinder(cx1, cy1, cr1);
  solver.set_block_size(bx, by);
  solver.initialize();

  std::cout << "LBM 2D D2Q9 BGK  [CUDA, FP32, fused]\n"
            << "  grid          : " << nx << " x " << ny << "\n"
            << "  Re            : " << Re << "\n"
            << "  u_in          : " << u_in << "\n"
            << "  tau           : " << solver.tau() << "\n"
            << "  block         : " << bx << " x " << by << "\n"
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

  if (probe_enabled) solver.set_probe(px, py, steps);

  XDMFWriter writer(out_pref, nx, ny);
  if (every > 0) writer.write_mask(solver);

  using clk = std::chrono::high_resolution_clock;
  const auto t0 = clk::now();

  for (std::size_t step = 1; step <= steps; ++step) {
    solver.step();

    if (every > 0 && step % every == 0) {
      solver.sync_to_host();
      writer.write_snapshot(solver, double(step));
      std::cout << "\r  step " << step << " / " << steps << std::flush;
    }
  }
  if (every > 0) std::cout << "\n";

  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::cerr << "CUDA error: " << cudaGetErrorString(err) << "\n";
    return 1;
  }
  const double dt    = std::chrono::duration<double>(clk::now() - t0).count();
  const double mlups = double(nx) * double(ny) * double(steps) / dt / 1.0e6;
  std::cout << "Wall time : " << dt    << " s\n"
            << "MLUPS     : " << mlups << "\n";

  // Copy probe buffer to host and write the CSV.
  if (probe_enabled) {
    std::vector<float> probe_host(2 * steps);
    solver.read_probes(probe_host.data());

    std::ofstream probe(probe_csv);
    probe << "step,ux,uy\n";
    for (std::size_t s = 0; s < steps; ++s)
      probe << (s+1) << ',' << probe_host[2*s  ]
                     << ',' << probe_host[2*s+1] << '\n';
  }

  return 0;
}
