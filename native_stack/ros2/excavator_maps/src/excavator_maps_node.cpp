// The excavator's height maps on ROS: self-filtered cabin and arm clouds (depth_to_cloud) + TF at each scan's stamp
// -> excavator_map.hpp, the same map fastdem_replay makes offline. Publishes the sim's map contract (sim-scratchpad
// ros2/LATEST.md): /excavator/heightmap(+/image) front, /fastdem/mapping/{height,image,age,cloud} surround,
// /excavator/maps/metadata (latched), TF world -> excavator_{front,surround}_map, and /fastdem/reset_map.
#include <chrono>
#include <cmath>
#include <memory>
#include <optional>
#include <sstream>
#include <string>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include "excavator_map.hpp"

namespace {
using sensor_msgs::msg::Image;
using sensor_msgs::msg::PointCloud2;
namespace em = excavator_map;

constexpr char kFrontFrame[] = "excavator_front_map";
constexpr char kSurroundFrame[] = "excavator_surround_map";
constexpr std::int16_t kUnknownMm = -32768;

// Heights go out in whole millimetres, as the recorded datasets store them.
std::int16_t millimetres(float h) { return std::isfinite(h) ? std::int16_t(std::lround(h * 1000.)) : kUnknownMm; }

class ExcavatorMaps : public rclcpp::Node {
 public:
  ExcavatorMaps() : Node("excavator_maps") {
    mapper_ = std::make_unique<em::Mapper>(declare_parameter("fastdem_config", std::string{}));
    const double view = declare_parameter("arm_min_view_deg", std::nan("")),
                 forward = declare_parameter("arm_min_forward_m", std::nan(""));
    if (std::isfinite(view)) rules_.min_view_deg = view;
    if (std::isfinite(forward)) rules_.min_forward_m = forward;
    pair_window_ns_ = std::int64_t(declare_parameter("pair_window_s", .1) * 1e9);
    limit_m_ = declare_parameter("height_color_limit_m", .12);
    world_ = declare_parameter("world_frame", std::string("world"));
    base_ = declare_parameter("base_frame", std::string("lower_carriage"));
    cabin_ = declare_parameter("cabin_frame", std::string("upper_carriage"));
    resetTf();

    const auto maps = rclcpp::QoS(1).reliable();
    pub_front_ = create_publisher<Image>("excavator/heightmap", maps);
    pub_front_image_ = create_publisher<Image>("excavator/heightmap/image", maps);
    pub_height_ = create_publisher<Image>("fastdem/mapping/height", maps);
    pub_height_image_ = create_publisher<Image>("fastdem/mapping/image", maps);
    pub_age_ = create_publisher<Image>("fastdem/mapping/age", maps);
    pub_cloud_ = create_publisher<PointCloud2>("fastdem/mapping/cloud", maps);
    pub_metadata_ = create_publisher<std_msgs::msg::String>("excavator/maps/metadata",
                                                            rclcpp::QoS(1).reliable().transient_local());
    tf_out_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    std_msgs::msg::String metadata;
    metadata.data = metadataJson(declare_parameter("robot_revision", std::string("unknown")));
    pub_metadata_->publish(metadata);

    sub_cabin_ = create_subscription<PointCloud2>(
        declare_parameter("cabin_topic", std::string("excavator/cameras/cabin/points")), 2,
        [this](PointCloud2::ConstSharedPtr m) {
          cabin_msg_ = m;
          cabin_wait_ = now_ns();
          tryUpdate();
        });
    sub_arm_ = create_subscription<PointCloud2>(
        declare_parameter("arm_topic", std::string("excavator/cameras/arm/points")), 2,
        [this](PointCloud2::ConstSharedPtr m) { arm_msg_ = m; tryUpdate(); });
    timer_ = create_wall_timer(std::chrono::milliseconds(10), [this] { tryUpdate(); });
    srv_reset_ = create_service<std_srvs::srv::Trigger>(
        "fastdem/reset_map", [this](std::shared_ptr<std_srvs::srv::Trigger::Request>,
                                     std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
          mapper_->reset();
          res->success = true;
          res->message = "Map reset";
          RCLCPP_INFO(get_logger(), "map reset by service call");
        });
    RCLCPP_INFO(get_logger(), "excavator maps: %s + %s at their scan stamps",
                sub_cabin_->get_topic_name(), sub_arm_->get_topic_name());
  }

 private:
  static std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
  static std::int64_t stamp_ns(const PointCloud2& m) { return rclcpp::Time(m.header.stamp).nanoseconds(); }

  // Steady clock and a fresh buffer after a clock jump back, as FastDEM's node: the sim clock's own jump
  // handling drops the static frames, and old dynamic TF would be rejected as old data for the jump's length.
  void resetTf() {
    tf_listener_.reset();
    tf_ = std::make_unique<tf2_ros::Buffer>(std::make_shared<rclcpp::Clock>(RCL_STEADY_TIME));
    tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_);  // own node and spin thread
  }

  std::optional<Eigen::Isometry3d> lookup(const std::string& target, const std::string& source,
                                          const builtin_interfaces::msg::Time& stamp) {
    try {
      return tf2::transformToEigen(tf_->lookupTransform(target, source, stamp, tf2::durationFromSec(.1)));
    } catch (const tf2::TransformException& e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "no TF %s <- %s at the scan stamp: %s", target.c_str(),
                           source.c_str(), e.what());
      return std::nullopt;
    }
  }

  std::optional<em::Scan> scan(const PointCloud2& m) {
    auto pose = lookup(world_, m.header.frame_id, m.header.stamp);
    if (!pose) return std::nullopt;
    em::Scan s;
    s.camera_to_world = *pose;
    s.points.reserve(std::size_t(m.width) * m.height);
    for (sensor_msgs::PointCloud2ConstIterator<float> x(m, "x"), y(m, "y"), z(m, "z"); x != x.end(); ++x, ++y, ++z)
      s.points.emplace_back(*x, *y, *z);
    return s;
  }

  // One update per cabin scan, with the arm scan nearest in time within the pair window (each used once). Waits up
  // to that window for an arm scan still in flight; without one (e.g. depth_to_cloud skipped a backward view) the
  // update is cabin only, which is what the native mapper does once its view rule drops the arm.
  void tryUpdate() {
    if (!cabin_msg_) return;
    const std::int64_t cabin_stamp = stamp_ns(*cabin_msg_);
    const bool paired = arm_msg_ && std::llabs(stamp_ns(*arm_msg_) - cabin_stamp) <= pair_window_ns_;
    if (!paired && now_ns() - cabin_wait_ < pair_window_ns_) return;
    const auto cabin_msg = std::move(cabin_msg_);
    cabin_msg_.reset();
    if (cabin_stamp + 1000000000 < last_stamp_) {  // clock reset (sim Stop, bag loop): old map and TF are void
      RCLCPP_WARN(get_logger(), "scan time jumped back %.2f s: map and TF cleared", (last_stamp_ - cabin_stamp) * 1e-9);
      mapper_->reset();
      resetTf();
      last_stamp_ = 0;
      arm_msg_.reset();
      return;
    }
    if (cabin_stamp <= last_stamp_) return;
    auto cabin = scan(*cabin_msg);
    auto slew = lookup(base_, cabin_, cabin_msg->header.stamp);
    if (!cabin || !slew) return;
    std::optional<em::Scan> arm;
    if (paired) {
      arm = scan(*arm_msg_);
      arm_msg_.reset();
    }
    const double yaw = std::atan2(slew->linear()(1, 0), slew->linear()(0, 0));
    const auto maps = mapper_->update(*cabin, arm ? &*arm : nullptr, yaw, rules_);
    last_stamp_ = cabin_stamp;
    publish(maps, yaw, cabin_msg->header.stamp);
  }

  template <typename T>
  Image image(const builtin_interfaces::msg::Time& stamp, const char* frame, int size, const char* encoding,
              const T* data) {
    Image m;
    m.header.stamp = stamp;
    m.header.frame_id = frame;
    m.height = m.width = size;
    m.encoding = encoding;
    m.step = size * sizeof(T);
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(data);
    m.data.assign(bytes, bytes + std::size_t(size) * size * sizeof(T));
    return m;
  }

  // Metres from whole millimetres (NaN unknown), and the gray preview: ground 128, +-limit 16..240, unknown 0.
  template <std::size_t N>
  void heights(const std::array<float, N>& h, std::vector<float>& metres, std::vector<std::uint8_t>& gray) const {
    metres.resize(N);
    gray.resize(N);
    for (std::size_t i = 0; i < N; ++i) {
      const std::int16_t mm = millimetres(h[i]);
      metres[i] = mm == kUnknownMm ? std::nanf("") : mm * 1e-3f;
      gray[i] = mm == kUnknownMm ? 0 : std::uint8_t(std::lrint(128 + 112 * std::clamp(mm / (1000 * limit_m_), -1., 1.)));
    }
  }

  void publish(const em::Maps& maps, double yaw, const builtin_interfaces::msg::Time& stamp) {
    std::vector<float> metres;
    std::vector<std::uint8_t> gray;
    heights(maps.front, metres, gray);
    pub_front_->publish(image(stamp, kFrontFrame, em::kFront, "32FC1", metres.data()));
    pub_front_image_->publish(image(stamp, kFrontFrame, em::kFront, "mono8", gray.data()));
    heights(maps.surround, metres, gray);
    pub_height_->publish(image(stamp, kSurroundFrame, em::kSurround, "32FC1", metres.data()));
    pub_height_image_->publish(image(stamp, kSurroundFrame, em::kSurround, "mono8", gray.data()));
    pub_age_->publish(image(stamp, kSurroundFrame, em::kSurround, "16UC1", maps.age.data()));
    if (pub_cloud_->get_subscription_count() > 0) publishCloud(metres, stamp);

    // The front grid turns with the cabin about the slew axis; the surround grid is the level undercarriage frame.
    geometry_msgs::msg::TransformStamped front, surround;
    front.header.stamp = surround.header.stamp = stamp;
    front.header.frame_id = surround.header.frame_id = world_;
    front.child_frame_id = kFrontFrame;
    surround.child_frame_id = kSurroundFrame;
    front.transform.rotation.z = std::sin(yaw / 2);
    front.transform.rotation.w = std::cos(yaw / 2);
    surround.transform.rotation.w = 1;
    tf_out_->sendTransform({front, surround});
  }

  // Known surround cell centres (x, y, height) for RViz, in excavator_surround_map.
  void publishCloud(const std::vector<float>& metres, const builtin_interfaces::msg::Time& stamp) {
    PointCloud2 cloud;
    cloud.header.stamp = stamp;
    cloud.header.frame_id = kSurroundFrame;
    sensor_msgs::PointCloud2Modifier modifier(cloud);
    modifier.setPointCloud2FieldsByString(1, "xyz");
    std::size_t known = 0;
    for (float h : metres) known += std::isfinite(h);
    modifier.resize(known);
    sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
    for (int r = 0; r < em::kSurround; ++r)
      for (int c = 0; c < em::kSurround; ++c) {
        const float h = metres[r * em::kSurround + c];
        if (!std::isfinite(h)) continue;
        *x = float(em::kSurroundMax - (r + .5) * em::kSurroundCell);
        *y = float(em::kSurroundMax - (c + .5) * em::kSurroundCell);
        *z = h;
        ++x, ++y, ++z;
      }
    cloud.is_dense = true;  // unknown cells are left out above
    pub_cloud_->publish(cloud);
  }

  std::string metadataJson(const std::string& revision) const {
    std::ostringstream j;
    j << "{\"backend\":\"robot excavator_maps (excavator_map.hpp + FastDEM)\",\"robot_revision\":\"" << revision
      << "\",\"front\":{\"x_m\":[" << em::kFrontXMax - em::kFront * em::kFrontCell << "," << em::kFrontXMax
      << "],\"y_m\":[" << -em::kFrontYMax << "," << em::kFrontYMax << "],\"cell_m\":" << em::kFrontCell
      << ",\"frame\":\"level_cabin_yaw\",\"frame_id\":\"" << kFrontFrame << "\"},\"surround\":{\"xy_m\":["
      << -em::kSurroundMax << "," << em::kSurroundMax << "],\"cell_m\":" << em::kSurroundCell << ",\"radius_m\":["
      << em::kNearRadius << "," << em::kFarRadius << "],\"frame\":\"level_undercarriage\",\"unknown_age_frames\":"
      << em::kUnknownAge << ",\"frame_id\":\"" << kSurroundFrame
      << "\"},\"height_units\":\"metres above registered sand reference; NaN unknown\","
         "\"layout\":\"row decreases X; column decreases Y; cell centres are half a cell inside bounds\","
         "\"gray\":{\"zero_height\":128,\"limit_m\":"
      << limit_m_
      << ",\"negative_limit\":16,\"positive_limit\":240,\"unknown\":0},\"age_units\":\"map updates (one per cabin "
         "scan, 5 Hz)\",\"age_unknown\":65535,\"clock_mode\":\"robot_system_time\",\"time_reference\":\"headers are "
         "the cabin depth frame's host arrival time in robot system time\",\"raw_depth\":\"board-only 16UC1 "
         "millimetres\"}";
    return j.str();
  }

  std::unique_ptr<em::Mapper> mapper_;
  em::ArmRules rules_;
  std::int64_t pair_window_ns_ = 0, last_stamp_ = 0, cabin_wait_ = 0;
  double limit_m_ = .12;
  std::string world_, base_, cabin_;
  std::unique_ptr<tf2_ros::Buffer> tf_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_out_;
  PointCloud2::ConstSharedPtr cabin_msg_, arm_msg_;
  rclcpp::Publisher<Image>::SharedPtr pub_front_, pub_front_image_, pub_height_, pub_height_image_, pub_age_;
  rclcpp::Publisher<PointCloud2>::SharedPtr pub_cloud_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_metadata_;
  rclcpp::Subscription<PointCloud2>::SharedPtr sub_cabin_, sub_arm_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr srv_reset_;
};
}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ExcavatorMaps>());
  rclcpp::shutdown();
  return 0;
}
