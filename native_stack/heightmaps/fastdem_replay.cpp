// Binary stdin/stdout adapter for excavator_map.hpp (the map the ROS node makes). See mapper.py's FastDEM.
// Per update in:  u32 scans (1 or 2, cabin first), f64 yaw, f64 arm_min_view_deg, f64 arm_min_forward_m (NaN = unset),
//                 then per scan: u32 count, f64[12] camera->world (3x4 row-major), f32[3 * count] camera-frame points.
// Per update out: f32 front[64 * 64], f32 surround[160 * 160] (m, NaN unknown), u16 age[160 * 160].
#include <cmath>
#include <cstdint>
#include <iostream>

#include "excavator_map.hpp"

namespace {
template <typename T>
bool read(T* buffer, std::size_t count) {
  return bool(std::cin.read(reinterpret_cast<char*>(buffer), count * sizeof(T)));
}

template <typename T, std::size_t N>
void write(const std::array<T, N>& values) {
  std::cout.write(reinterpret_cast<const char*>(values.data()), sizeof(values));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  excavator_map::Mapper mapper(argv[1]);
  std::uint32_t scans;
  while (read(&scans, 1)) {
    double header[3];
    if (scans < 1 || scans > 2 || !read(header, 3)) return 3;
    excavator_map::Scan scan[2];
    for (std::uint32_t k = 0; k < scans; ++k) {
      std::uint32_t count;
      double transform[12];
      if (!read(&count, 1) || count > 307200 || !read(transform, 12)) return 3;
      std::vector<float> points(3 * count);
      if (count && !read(points.data(), points.size())) return 3;
      scan[k].camera_to_world.matrix().topRows<3>() =
          Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>>(transform);
      scan[k].points.resize(count);
      for (std::size_t i = 0; i < count; ++i)
        scan[k].points[i] = {points[3 * i], points[3 * i + 1], points[3 * i + 2]};
    }
    excavator_map::ArmRules rules;
    if (std::isfinite(header[1])) rules.min_view_deg = header[1];
    if (std::isfinite(header[2])) rules.min_forward_m = header[2];
    const auto maps = mapper.update(scan[0], scans == 2 ? &scan[1] : nullptr, header[0], rules);
    write(maps.front);
    write(maps.surround);
    write(maps.age);
    std::cout.flush();
    if (!std::cout) return 4;
  }
  return std::cin.eof() ? 0 : 3;
}
