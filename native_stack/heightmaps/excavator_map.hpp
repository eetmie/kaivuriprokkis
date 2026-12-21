// The excavator height map: one implementation for the live ROS node (native_stack/ros2/excavator_maps) and
// fastdem_replay (offline replay, the native logger). Port of mapper.py's update(): front median raster with arm
// fill, cabin-first arm fill for FastDEM, surround sampled on the annulus, age in map updates.
// Inputs per update: self-filtered camera points (camera frame) and each camera's pose in the level ground frame
// (world: ground origin on the slew axis, z up), cabin first. Header-only so both builds just include it.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <fastdem/fastdem.hpp>

namespace excavator_map {

constexpr int kFront = 64;           // front grid: cabin yaw, x in [0.1, 0.9], y in [-0.4, 0.4]
constexpr double kFrontCell = .0125;
constexpr double kFrontXMax = .9, kFrontYMax = .4;
constexpr int kSurround = 160;       // surround grid: undercarriage, x and y in [-0.8, 0.8]
constexpr double kSurroundCell = .01;
constexpr double kSurroundMax = .8;
constexpr double kNearRadius = .14, kFarRadius = .80;  // the surround annulus, also the point filter
constexpr double kHeightLimit = .30;  // |z| above the ground reference
constexpr double kMinDepth = .10;     // camera-frame z
constexpr std::uint16_t kUnknownAge = 65535;

struct Scan {
  std::vector<Eigen::Vector3f> points;  // camera frame
  Eigen::Isometry3d camera_to_world = Eigen::Isometry3d::Identity();
};

struct Maps {
  std::array<float, kFront * kFront> front;           // m, NaN unknown; rows decrease x, columns decrease y
  std::array<float, kSurround * kSurround> surround;  // m, NaN unknown (and outside the annulus)
  std::array<std::uint16_t, kSurround * kSurround> age;  // map updates since a scan last hit the cell
};

struct ArmRules {
  std::optional<double> min_view_deg;   // arm camera unused when its optical axis tips back past this
  std::optional<double> min_forward_m;  // arm points nearer than this in front of the slew axis dropped
};

namespace detail {
// mapper.cells: flat index of a cell in a grid whose cell (0, 0) has its corner at (xmax, ymax), or -1.
inline int cell(double x, double y, double xmax, double ymax, int size, double size_m) {
  const int r = int(std::floor((xmax - x) / size_m)), c = int(std::floor((ymax - y) / size_m));
  return r >= 0 && r < size && c >= 0 && c < size ? r * size + c : -1;
}

// mapper.raster: median z per front cell of world points turned into the cabin's yaw.
inline void raster(const std::vector<Eigen::Vector3d>& world, double yaw, std::array<float, kFront * kFront>& out) {
  const double c = std::cos(yaw), s = std::sin(yaw);
  std::vector<std::pair<int, double>> cells;
  cells.reserve(world.size());
  for (const auto& p : world) {
    const int i = cell(p.x() * c + p.y() * s, -p.x() * s + p.y() * c, kFrontXMax, kFrontYMax, kFront, kFrontCell);
    if (i >= 0) cells.emplace_back(i, p.z());
  }
  std::sort(cells.begin(), cells.end());
  out.fill(std::numeric_limits<float>::quiet_NaN());
  for (std::size_t a = 0; a < cells.size();) {
    std::size_t b = a;
    while (b < cells.size() && cells[b].first == cells[a].first) ++b;
    const std::size_t n = b - a;
    out[cells[a].first] = float((cells[a + (n - 1) / 2].second + cells[a + n / 2].second) / 2);
    a = b;
  }
}
}  // namespace detail

class Mapper {
 public:
  explicit Mapper(const std::string& fastdem_yaml)
      : map_(kSurround * kSurroundCell, kSurround * kSurroundCell, kSurroundCell, "undercarriage"),
        mapper_(map_, fastdem::loadConfig(fastdem_yaml)) {
    mapper_.setMappingMode(fastdem::MappingMode::GLOBAL);
    // Base = world: the height and range filters work about the slew axis at the ground reference.
    mapper_.setHeightFilter(-float(kHeightLimit), float(kHeightLimit)).setRangeFilter(.10f, .90f);
    last_.fill(-1);
    mapper_.onScanRasterized([this](const fastdem::PointCloud& cloud) {
      for (std::size_t i = 0; i < cloud.size(); ++i) {
        const auto p = cloud.point(i);
        const int r = int(std::floor((kSurroundMax - p.x()) / kSurroundCell));
        const int c = int(std::floor((kSurroundMax - p.y()) / kSurroundCell));
        if (r >= 0 && r < kSurround && c >= 0 && c < kSurround) last_[r * kSurround + c] = frame_;
      }
    });
  }

  /// Forget the terrain (age continues counting).
  void reset() {
    mapper_.reset();
    last_.fill(-1);
  }

  /// One map update from the cabin scan and optionally the arm scan (mapper.update).
  Maps update(const Scan& cabin, const Scan* arm, double yaw, const ArmRules& rules) {
    Maps out;
    const double c = std::cos(yaw), s = std::sin(yaw);
    std::vector<Eigen::Vector3f> cabin_points;
    const auto cabin_world = filtered(cabin, cabin_points);
    detail::raster(cabin_world, yaw, out.front);
    integrate(cabin_points, cabin.camera_to_world);

    // Looking back past the limit the arm camera sees the machine and far clutter, not the dig area.
    if (arm) {
      const Eigen::Vector3d axis = arm->camera_to_world.linear().col(2);
      const double view = std::atan2(axis.x() * c + axis.y() * s, -axis.z()) * 180 / M_PI;
      if (!rules.min_view_deg || view >= *rules.min_view_deg) {
        std::vector<Eigen::Vector3f> arm_points;
        auto arm_world = filtered(*arm, arm_points);
        if (rules.min_forward_m) {  // nothing nearer than where the cabin camera starts seeing
          std::size_t k = 0;
          for (std::size_t i = 0; i < arm_world.size(); ++i)
            if (arm_world[i].x() * c + arm_world[i].y() * s >= *rules.min_forward_m) {
              arm_world[k] = arm_world[i];
              arm_points[k++] = arm_points[i];
            }
          arm_world.resize(k);
          arm_points.resize(k);
        }
        std::array<float, kFront * kFront> arm_front;
        detail::raster(arm_world, yaw, arm_front);
        for (int i = 0; i < kFront * kFront; ++i)
          if (std::isnan(out.front[i])) out.front[i] = arm_front[i];
        // Cabin first: the arm adds only cells the cabin camera did not see in this update.
        std::vector<char> seen(kSurround * kSurround, 0);
        for (const auto& p : cabin_world) {
          const int i = surround_cell(p);
          if (i >= 0) seen[i] = 1;
        }
        std::vector<Eigen::Vector3f> fill;
        for (std::size_t i = 0; i < arm_world.size(); ++i) {
          const int k = surround_cell(arm_world[i]);
          if (k >= 0 && !seen[k]) fill.push_back(arm_points[i]);
        }
        integrate(fill, arm->camera_to_world);
      }
    }

    for (int r = 0; r < kSurround; ++r)
      for (int col = 0; col < kSurround; ++col) {
        const int i = r * kSurround + col;
        const double x = kSurroundMax - (r + .5) * kSurroundCell, y = kSurroundMax - (col + .5) * kSurroundCell;
        const double radius = std::hypot(x, y);
        const float h = radius >= kNearRadius && radius <= kFarRadius
                            ? map_.elevationAt(nanogrid::Position(x, y))
                            : std::numeric_limits<float>::quiet_NaN();
        out.surround[i] = h;
        out.age[i] = std::isfinite(h) && last_[i] >= 0 ? std::uint16_t(std::min(frame_ - last_[i], 65534))
                                                       : kUnknownAge;
      }
    ++frame_;
    return out;
  }

 private:
  static int surround_cell(const Eigen::Vector3d& p) {
    return detail::cell(p.x(), p.y(), kSurroundMax, kSurroundMax, kSurround, kSurroundCell);
  }

  // mapper.scan's point filter: annulus about the slew axis, |z| <= 0.30 m, camera z >= 0.10 m.
  static std::vector<Eigen::Vector3d> filtered(const Scan& scan, std::vector<Eigen::Vector3f>& kept) {
    std::vector<Eigen::Vector3d> world;
    world.reserve(scan.points.size());
    kept.reserve(scan.points.size());
    for (const auto& p : scan.points) {
      const Eigen::Vector3d w = scan.camera_to_world * p.cast<double>();
      const double radius = std::hypot(w.x(), w.y());
      if (radius >= kNearRadius && radius <= kFarRadius && std::abs(w.z()) <= kHeightLimit && p.z() >= kMinDepth) {
        world.push_back(w);
        kept.push_back(p);
      }
    }
    return world;
  }

  void integrate(const std::vector<Eigen::Vector3f>& points, const Eigen::Isometry3d& camera_to_world) {
    if (points.empty()) return;
    fastdem::PointCloud cloud;
    cloud.reserve(points.size());
    for (const auto& p : points) cloud.add(p.x(), p.y(), p.z());
    mapper_.integrate(cloud, camera_to_world, Eigen::Isometry3d::Identity());
  }

  fastdem::ElevationMap map_;
  fastdem::FastDEM mapper_;
  std::array<int, kSurround * kSurround> last_;
  int frame_ = 0;
};

}  // namespace excavator_map
