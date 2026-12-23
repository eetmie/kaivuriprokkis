// The live ROS 2 bridge of the Kaivuri native stack (kaivuri_bridge.py live, in C++; the Python one remains for
// replay): the topics the Isaac sim publishes and accepts. Read-only (STATUS polls) unless commands is true.
// State and commands, IR and depth each run on their own executor thread, so a late one does not hold the others.
//
// Published (wall-clock stamps; frames from the shared URDF):
//   /joint_states, /excavator/joint_angles, /excavator/feedback_healthy, /excavator/adapter_info (1 Hz)
//   /excavator/applied_command: the controller's valve demand, whoever drives it, signs as /excavator/command
//   /excavator/cameras/<name>/{image_raw,camera_info} (IR mono8), .../depth/{image_raw,camera_info} (16UC1 mm)
//   /tf world -> lower_carriage (measured chassis tilt), /tf_static camera frames (<name>_camera, the depth image's,
//   with calibration; <name>_ir_optical, the IR image's, with kaivuri-camera --depth)
//   /excavator/episode with a gamepad: A starts an episode / ends it as a success, B ends it as a failure
// commands: /excavator/command [slew, lift, tilt, scoop] in [-1, 1] -> native DRIVE on this one connection. The
// controller is armed only from an all-zero command, a command older than 150 ms or invalid disarms, and pump
// permission is never taken from ROS: X on the gamepad toggles it.
#include "kaivuri/frame_store.hpp"
#include "kaivuri/gamepad.hpp"
#include "kaivuri/pi05_policy.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <optional>
#include <thread>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>
#include <yaml-cpp/yaml.h>

namespace {
namespace fs = std::filesystem;
using kaivuri::Operation;
using kaivuri::pi05::ControlLink;
using kaivuri::pi05::Plan;
using geometry_msgs::msg::TransformStamped;
using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::Image;

constexpr const char *kAxes = "slew,lift,tilt,scoop";
const std::array<const char *, 4> kAxisNames{"slew", "lift", "tilt", "scoop"};
const std::vector<std::string> kUrdfJoints{"revolute_carriage", "revolute_lift", "revolute_tilt", "revolute_tool"};
// URDF position = native angle + offset (see kaivuri_bridge.py: the two geometries).
constexpr std::array<double, 4> kUrdfOffset{0., 0., -.02813, .00355};
const Eigen::Vector3d kCabinShift(0, 0, .014); // slew-link origin 14 mm above upper_carriage's
constexpr double kArmTurn = .02813;            // tilt_boom is turned this far about +y from the native arm link
constexpr int64_t kCommandTimeoutNs = 150'000'000;
constexpr int64_t kMaxFrameAgeNs = 500'000'000;

bool flag(const YAML::Node &s, const char *key) { return s[key] && !s[key].IsNull() && s[key].as<bool>(); }

void set_transform(TransformStamped &m, const Eigen::Vector3d &t, double x, double y, double z, double w) {
    m.transform.translation.x = t.x(), m.transform.translation.y = t.y(), m.transform.translation.z = t.z();
    m.transform.rotation.x = x, m.transform.rotation.y = y, m.transform.rotation.z = z, m.transform.rotation.w = w;
}

void set_transform(TransformStamped &m, const Eigen::Vector3d &t, const Eigen::Matrix3d &R) {
    Eigen::Quaterniond q(R);
    if (q.w() < 0) // as the Python's matrix_quat: w >= 0
        q.coeffs() *= -1;
    set_transform(m, t, q.x(), q.y(), q.z(), q.w());
}

std_msgs::msg::Float32MultiArray axis_values(const std::array<double, 4> &v) {
    std_msgs::msg::Float32MultiArray m;
    m.data.assign(v.begin(), v.end());
    m.layout.dim.resize(1);
    m.layout.dim[0].label = kAxes, m.layout.dim[0].size = 4, m.layout.dim[0].stride = 4;
    return m;
}

// The newest frame of a kaivuri-camera store, each once and at most 0.5 s old.
class Reader {
  public:
    explicit Reader(const fs::path &path) : handle_(kaivuri_frame_open(path.c_str())) {
        if (!handle_)
            throw std::runtime_error("cannot open native frame store: " + path.string());
    }
    ~Reader() { kaivuri_frame_close(handle_); }
    Reader(const Reader &) = delete;
    Reader &operator=(const Reader &) = delete;
    // Metadata of a new frame read into pixels, and its age in ns; nullopt if none.
    std::optional<std::pair<FrameMetadata, int64_t>> read(void *pixels, size_t capacity) {
        FrameMetadata m{};
        // 0 is also "the camera holds the lock": retry briefly, or a timer at the map rate loses the whole tick.
        int got = 0;
        for (int tries = 0; (got = kaivuri_frame_read(handle_, &m, pixels, capacity)) == 0 && tries < 10; ++tries)
            std::this_thread::sleep_for(std::chrono::microseconds(300));
        if (got < 0)
            throw std::runtime_error("invalid frame reader arguments or insufficient pixel capacity");
        const int64_t age = int64_t(kaivuri::monotonic_ns()) - int64_t(m.host_monotonic_ns);
        if (got == 0 || age < 0 || age > kMaxFrameAgeNs || m.sequence == sequence_)
            return std::nullopt;
        sequence_ = m.sequence;
        return std::make_pair(m, age);
    }

  private:
    void *handle_;
    uint64_t sequence_ = 0;
};

struct IrCamera {
    std::string frame;
    std::unique_ptr<Reader> reader;
    CameraInfo info;
    rclcpp::Publisher<Image>::SharedPtr pub;
    rclcpp::Publisher<CameraInfo>::SharedPtr pub_info; // null without kaivuri-camera --depth (no intrinsics)
};

struct DepthCamera {
    std::string frame;
    std::unique_ptr<Reader> reader;
    bool rotate;
    double mm; // camera depth units per mm
    std::vector<uint16_t> z;
    CameraInfo info;
    rclcpp::Publisher<Image>::SharedPtr pub;
    rclcpp::Publisher<CameraInfo>::SharedPtr pub_info;
};

// kaivuri-camera's intrinsics (SDK values of rectified, unrotated pixels) for the published pixels: turned with them.
// shift: the depth image's disparity shift, which moves its pixels that far to the left (sand_height.depth_ppx).
CameraInfo camera_info(const YAML::Node &i, bool turned, int shift = 0) {
    const uint32_t w = i["width"].as<uint32_t>(), h = i["height"].as<uint32_t>();
    const double fx = i["fx"].as<double>(), fy = i["fy"].as<double>();
    const double raw = i["ppx"].as<double>() - shift, ppx = turned ? w - 1 - raw : raw;
    const double ppy = turned ? h - 1 - i["ppy"].as<double>() : i["ppy"].as<double>();
    CameraInfo m;
    m.width = w, m.height = h, m.distortion_model = "plumb_bob", m.d.assign(5, 0.);
    m.k = {fx, 0., ppx, 0., fy, ppy, 0., 0., 1.};
    m.r = {1., 0., 0., 0., 1., 0., 0., 0., 1.};
    m.p = {fx, 0., ppx, 0., 0., fy, ppy, 0., 0., 0., 1., 0.};
    return m;
}

// The IR image's frame in the depth image's. kaivuri-camera's extrinsics are the SDK's: they map a point the other way
// (p_ir = R p_depth + t) and are for unrotated pixels, while both frames here are turned with the published pixels.
void set_ir_transform(TransformStamped &m, const YAML::Node &extrinsics, bool turned) {
    const auto r = extrinsics["rotation_column_major"].as<std::array<double, 9>>();
    const auto t = extrinsics["translation_m"].as<std::array<double, 3>>();
    const Eigen::Matrix3d R = Eigen::Map<const Eigen::Matrix3d>(r.data()).transpose(); // Eigen is column-major too
    const Eigen::DiagonalMatrix<double, 3> turn(turned ? -1 : 1, turned ? -1 : 1, 1);
    set_transform(m, turn * (R * -Eigen::Vector3d(t.data())), Eigen::Matrix3d(turn * R * turn));
}

std::string first_joystick() {
    std::vector<std::string> found;
    std::error_code error;
    for (const auto &e : fs::directory_iterator("/dev/input/by-id", error)) {
        const auto name = e.path().filename().string();
        if (name.size() >= 15 && name.compare(name.size() - 15, 15, "-event-joystick") == 0)
            found.push_back(e.path().string());
    }
    std::sort(found.begin(), found.end());
    return found.empty() ? "" : found.front();
}

class Bridge : public rclcpp::Node {
  public:
    Bridge() : Node("kaivuri_bridge") {
        auto text = [this](const char *name, const char *value) { return declare_parameter<std::string>(name, value); };
        const fs::path frames = text("frames", "/tmp/kvr-ros/cameras");
        const auto calibration = text("calibration", ""), gamepad = text("gamepad", "none");
        task_ = text("task", "dig the sand");
        info_.data = text("adapter_info", "");
        commands_ = declare_parameter("commands", false);
        const double state_hz = declare_parameter("state_hz", 100.), camera_hz = declare_parameter("camera_hz", 30.),
                     depth_hz = declare_parameter("depth_hz", 5.);
        link_.emplace(text("socket", "/tmp/kvr-ros/control.sock"));
        const auto profile = YAML::LoadFile(text("profile", ""));
        const auto norm = profile["normalization"]["joint_angles"];
        for (int i = 0; i < 4; ++i) {
            lo_[i] = norm["min"][i].as<double>(), hi_[i] = norm["max"][i].as<double>();
            sign_[i] = profile["native_angle_sign"][i].as<double>();
            command_sign_[i] = profile["native_command_sign"][i].as<double>();
            if (std::abs(command_sign_[i]) != 1) // or applied_command is not on_command's inverse
                throw std::runtime_error("native_command_sign must be 1 or -1 on every axis");
        }

        pub_joints_ = create_publisher<sensor_msgs::msg::JointState>("joint_states", 10);
        pub_applied_ = create_publisher<std_msgs::msg::Float32MultiArray>("excavator/applied_command", 10);
        pub_angles_ = create_publisher<std_msgs::msg::Float32MultiArray>("excavator/joint_angles", 10);
        pub_health_ = create_publisher<std_msgs::msg::Bool>("excavator/feedback_healthy", 10);
        pub_info_ = create_publisher<std_msgs::msg::String>("excavator/adapter_info", 10);
        pub_episode_ = create_publisher<std_msgs::msg::String>("excavator/episode",
                                                               rclcpp::QoS(10).transient_local());
        std::vector<TransformStamped> frames_static;
        for (const auto &n : profile["cameras"]) {
            const auto name = n.as<std::string>(), topic = "excavator/cameras/" + name;
            const auto cam = profile["cameras_native"][name];
            const auto serial = cam["serial"].as<std::string>();
            const bool turned = cam["rotation_deg"] && cam["rotation_deg"].as<int>() == 180;
            auto &ir = ir_.emplace_back();
            ir.frame = name + "_ir_optical";
            ir.pub = create_publisher<Image>(topic + "/image_raw", 2);
            const auto ir_path = frames / (serial + "-ir" + cam["ir_index"].as<std::string>() + ".frame");
            if (fs::exists(ir_path))
                ir.reader = std::make_unique<Reader>(ir_path);
            auto path = frames / (serial + "-depth.frame");
            if (!fs::exists(path)) // kaivuri-camera without --depth
                continue;
            const auto c = YAML::LoadFile(fs::path(path).replace_extension(".json"));
            // The camera frame is turned with the published pixels (static TF), so is the principal point.
            ir.info = camera_info(c["ir_intrinsics"], turned);
            ir.pub_info = create_publisher<CameraInfo>(topic + "/camera_info", 2);
            auto &d = depth_.emplace_back();
            d.frame = name + "_camera";
            d.reader = std::make_unique<Reader>(path);
            // kaivuri-camera --rotate-180 turns depth as well as IR: turn the pixels only if the store differs.
            d.rotate = turned != (c["rotation_deg"] && c["rotation_deg"].as<int>() == 180);
            d.mm = c["depth_scale_m"].as<double>() * 1e3;
            d.info = camera_info(c["depth_intrinsics"], turned,
                                 c["disparity_shift"] ? c["disparity_shift"].as<int>() : 0);
            d.z.resize(size_t(d.info.width) * d.info.height);
            d.pub = create_publisher<Image>(topic + "/depth/image_raw", 2);
            d.pub_info = create_publisher<CameraInfo>(topic + "/depth/camera_info", 2);
            auto &m = frames_static.emplace_back();
            m.header.stamp = now(), m.header.frame_id = d.frame, m.child_frame_id = ir.frame;
            set_ir_transform(m, c["depth_to_ir_extrinsics"], turned);
        }

        const auto pad_path = gamepad == "auto" ? first_joystick() : gamepad == "none" ? "" : gamepad;
        if (!pad_path.empty()) {
            pad_.emplace(pad_path);
            held_ = pad_->keys;
        }
        chassis_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
        if (!calibration.empty())
            add_camera_frames(frames_static, YAML::LoadFile(calibration), profile);
        if (!frames_static.empty()) {
            static_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);
            static_->sendTransform(frames_static);
        }

        // The control socket, the pad and the arming state belong to one group; IR and depth get their own. The node
        // holds its groups weakly: keep them.
        auto group = [this] {
            return groups_.emplace_back(create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive));
        };
        auto control = group();
        auto every = [](double hz) { return std::chrono::nanoseconds(int64_t(1e9 / hz)); };
        timers_.push_back(create_wall_timer(every(state_hz), [this] { poll_state(); }, control));
        timers_.push_back(create_wall_timer(every(camera_hz), [this] { poll_images(); }, group()));
        if (!depth_.empty())
            timers_.push_back(create_wall_timer(every(depth_hz), [this] { poll_depth(); }, group()));
        timers_.push_back(create_wall_timer(std::chrono::seconds(1), [this] { pub_info_->publish(info_); }));
        if (commands_) {
            rclcpp::SubscriptionOptions options;
            options.callback_group = control;
            command_sub_ = create_subscription<std_msgs::msg::Float32MultiArray>(
                "excavator/command", 1, [this](const std_msgs::msg::Float32MultiArray &m) { on_command(m); },
                options);
        }
    }

  private:
    void add_camera_frames(std::vector<TransformStamped> &msgs, const YAML::Node &cal, const YAML::Node &profile) {
        track_pivot_ = cal["track_pivot_m"] ? cal["track_pivot_m"].as<double>() : 0.;
        struct Mount {
            const char *name, *parent, *key;
            int link;
        };
        for (const auto &[name, parent, key, link] :
             {Mount{"cabin", "upper_carriage", "cam2", 0}, Mount{"arm", "tilt_boom", "cam1", 2}}) {
            const auto c = cal["cameras"][key];
            if (!c)
                continue;
            if (c["link"].as<int>() != link)
                throw std::runtime_error(std::string(name) + " camera is calibrated on native link " +
                                         c["link"].as<std::string>() + ", expected " + std::to_string(link));
            // shortcut: cabin_shift_xy_m (the overlap step's fudge for the wrist camera) is dropped, as in the Python
            Eigen::Matrix3d R;
            Eigen::Vector3d t;
            for (int r = 0; r < 3; ++r) {
                t[r] = c["translation_camera_to_link_m"][r].as<double>();
                for (int k = 0; k < 3; ++k)
                    R(r, k) = c["rotation_camera_to_link"][r][k].as<double>();
            }
            const auto turn = profile["cameras_native"][name]["rotation_deg"];
            if (turn && turn.as<int>() == 180) // published pixels are turned: turn the frame too
                R = R * Eigen::Vector3d(-1, -1, 1).asDiagonal();
            if (std::string(parent) == "tilt_boom") {
                const Eigen::Matrix3d turn_y = Eigen::AngleAxisd(kArmTurn, Eigen::Vector3d::UnitY()).matrix();
                R = turn_y * R, t = turn_y * t;
            } else {
                t += kCabinShift;
            }
            auto &m = msgs.emplace_back();
            m.header.stamp = now();
            m.header.frame_id = parent, m.child_frame_id = std::string(name) + "_camera";
            set_transform(m, t, R);
        }
    }

    bool active() const { return state_ == "arming" || state_ == "armed"; }

    void disarm(const char *reason) {
        link_->send(Operation::Disarm);
        if (active()) {
            RCLCPP_WARN(get_logger(), "disarmed: %s", reason);
            state_ = "disarmed";
        }
    }

    void drive(const kaivuri::Commands &row, uint32_t flags) {
        Plan plan;
        plan.rows = {row};
        plan.fps = 30;
        link_->send(Operation::Drive, flags, &plan);
    }

    void on_command(const std_msgs::msg::Float32MultiArray &msg) {
        const auto &v = msg.data;
        if (v.size() != 4 || std::any_of(v.begin(), v.end(), [](float x) { return !(std::abs(x) <= 1); }))
            return disarm("invalid command");
        last_command_ns_ = kaivuri::monotonic_ns();
        const uint32_t flags = kaivuri::deadman_flag | (pump_ ? kaivuri::pump_flag : 0);
        if (state_ == "armed") {
            drive({v[0] * command_sign_[0], v[1] * command_sign_[1], v[2] * command_sign_[2],
                   v[3] * command_sign_[3], 0., 0.},
                  flags);
        } else if (!state_.empty() && std::all_of(v.begin(), v.end(), [](float x) { return x == 0; })) {
            if (state_ == "fault" || state_ == "decaying") // arming, and leaving a fault, only from neutral demand
                link_->send(Operation::Disarm);
            drive({}, flags | kaivuri::arm_flag);
        }
    }

    void poll_pad() {
        try {
            pad_->poll_events();
        } catch (const std::exception &e) { // lost pad: no way to take the pump back, so take it now
            pad_.reset(), pump_ = false;
            RCLCPP_ERROR(get_logger(), "%s; pump permission off", e.what());
            if (commands_)
                disarm("gamepad lost");
            return;
        }
        for (int b : {BTN_X, BTN_A, BTN_B}) {
            const bool pressed = pad_->keys[b] && !held_[b];
            held_[b] = pad_->keys[b];
            if (!pressed)
                continue;
            if (b == BTN_X) {
                pump_ = !pump_;
                RCLCPP_INFO(get_logger(), "pump permission %s", pump_ ? "ON" : "OFF");
            } else if (b == BTN_A || running_) {
                running_ = !running_;
                episode_ += running_;
                std::string event = running_ ? "{\"event\": \"start\", \"task\": " + kaivuri::json_quote(task_)
                                             : std::string("{\"event\": \"end\", \"success\": ") +
                                                   (b == BTN_A ? "true" : "false");
                char tail[96];
                std::snprintf(tail, sizeof(tail), ", \"episode\": %d, \"time_s\": %.6f}", episode_,
                              now().seconds());
                std_msgs::msg::String m;
                m.data = event + tail;
                pub_episode_->publish(m);
                RCLCPP_INFO(get_logger(), "%s", m.data.c_str());
            }
        }
    }

    void poll_state() {
        if (pad_)
            poll_pad();
        const auto s = YAML::Load(link_->status());
        const auto state = s["state"].as<std::string>();
        if (commands_) {
            state_ = flag(s, "imu_healthy") ? state : "";
            const bool stale = !last_command_ns_ || kaivuri::monotonic_ns() - last_command_ns_ > uint64_t(kCommandTimeoutNs);
            if ((state == "arming" || state == "armed") && (stale || state_.empty()))
                disarm(stale ? "command timeout" : "IMU unhealthy");
        }
        const auto stamp = now();
        std::array<double, 4> q, v, applied;
        for (int i = 0; i < 4; ++i) {
            q[i] = s["angles_rad"][i].as<double>();
            applied[i] = command_sign_[i] * s["applied_action"][i].as<double>();
        }
        q[0] = std::remainder(q[0], 2 * M_PI);
        sensor_msgs::msg::JointState js;
        js.header.stamp = stamp, js.name = kUrdfJoints;
        for (int i = 0; i < 4; ++i)
            js.position.push_back(q[i] + kUrdfOffset[i]);
        pub_joints_->publish(js);
        pub_applied_->publish(axis_values(applied)); // it has no stamp: it belongs to the joint_states before it
        publish_chassis(s, stamp);

        std::string out;
        for (int i = 0; i < 4; ++i) {
            v[i] = 2 * (sign_[i] * q[i] - lo_[i]) / (hi_[i] - lo_[i]) - 1;
            if (std::abs(v[i]) > 1)
                out += (out.empty() ? "" : ", ") + std::string(kAxisNames[i]);
        }
        const auto reason = s["reason"] ? s["reason"].as<std::string>() : "";
        const std::string problem = state == "fault"            ? "controller " + reason
                                    : !flag(s, "imu_healthy")   ? "IMU unhealthy"
                                    : !flag(s, "fk_valid")      ? "FK invalid"
                                    : !out.empty()              ? "angles out of bounds: " + out
                                                                : "";
        if (problem != problem_) {
            if (problem.empty())
                RCLCPP_INFO(get_logger(), "feedback healthy");
            else
                RCLCPP_WARN(get_logger(), "%s", problem.c_str());
            problem_ = problem;
        }
        std_msgs::msg::Bool healthy;
        healthy.data = problem.empty();
        pub_health_->publish(healthy);
        if (problem.empty()) // the contract rejects out-of-range state rather than clipping it
            pub_angles_->publish(axis_values(v));
    }

    // world (the native level base: ground origin, z up) -> URDF lower_carriage from the measured chassis tilt. As
    // heightmaps/mapper.pose_at: the machine tips about the track end on the low side, track_pivot_m off the slew axis.
    // A controller whose FK already does that (fk_tilt_pivot_m above 0) needs no shift here.
    void publish_chassis(const YAML::Node &s, const rclcpp::Time &stamp) {
        const auto tilt = s["cabin_tilt_quat_wxyz"], joints = s["fk_joint_xyz_m"];
        if (!flag(s, "fk_valid") || !tilt.IsSequence() || !joints.IsSequence())
            return;
        const double w = tilt[0].as<double>(), x = tilt[1].as<double>(), y = tilt[2].as<double>(),
                     z = tilt[3].as<double>();
        const Eigen::Matrix3d R = Eigen::Quaterniond(w, x, y, z).toRotationMatrix();
        const double pivot = s["fk_tilt_pivot_m"].as<double>(0.) > 0 ? 0. : track_pivot_;
        const double end = R(2, 0) > 0 ? -pivot : pivot;
        const Eigen::Vector3d slew(joints[0][0].as<double>(), joints[0][1].as<double>(), joints[0][2].as<double>());
        // fk_joint_xyz_m[0] is the slew origin; lower_carriage sits kCabinShift below it.
        const Eigen::Vector3d t = slew - R * kCabinShift + end * (Eigen::Vector3d::UnitX() - R.col(0));
        TransformStamped m;
        m.header.stamp = stamp, m.header.frame_id = "world", m.child_frame_id = "lower_carriage";
        set_transform(m, t, x, y, z, w);
        chassis_->sendTransform(m);
    }

    void poll_images() {
        for (auto &cam : ir_) {
            if (!cam.reader)
                continue;
            auto m = std::make_unique<Image>();
            m->data.resize(640 * 480);
            const auto got = cam.reader->read(m->data.data(), m->data.size());
            if (!got)
                continue;
            const auto &[meta, age] = *got;
            const auto stamp = now() - rclcpp::Duration::from_nanoseconds(age); // the age is the read's
            m->data.resize(meta.pixel_bytes);
            m->header.stamp = stamp;
            m->header.frame_id = cam.frame;
            m->height = meta.height, m->width = meta.width, m->encoding = "mono8", m->step = meta.width;
            if (cam.pub_info) {
                auto info = std::make_unique<CameraInfo>(cam.info);
                info->header = m->header;
                cam.pub_info->publish(std::move(info));
            }
            cam.pub->publish(std::move(m));
        }
    }

    void poll_depth() {
        for (auto &d : depth_) {
            const auto got = d.reader->read(d.z.data(), d.z.size() * 2);
            if (!got)
                continue;
            const auto &[meta, age] = *got;
            const auto stamp = now() - rclcpp::Duration::from_nanoseconds(age); // the age is the read's
            const size_t n = size_t(meta.width) * meta.height;
            if (d.mm != 1) // finer camera units: ROS depth is mm
                for (size_t i = 0; i < n; ++i)
                    d.z[i] = uint16_t(std::min(std::nearbyint(d.z[i] * d.mm), 65535.));
            if (d.rotate)
                std::reverse(d.z.begin(), d.z.begin() + n);
            auto m = std::make_unique<Image>();
            m->header.stamp = stamp;
            m->header.frame_id = d.frame;
            m->height = meta.height, m->width = meta.width, m->encoding = "16UC1", m->step = 2 * meta.width;
            m->data.resize(2 * n);
            std::memcpy(m->data.data(), d.z.data(), 2 * n);
            auto info = std::make_unique<CameraInfo>(d.info);
            info->header = m->header, info->height = m->height, info->width = m->width;
            d.pub_info->publish(std::move(info));
            d.pub->publish(std::move(m));
        }
    }

    std::optional<ControlLink> link_;
    std::optional<kaivuri::Pad> pad_;
    std::array<bool, KEY_CNT> held_{};
    std::vector<IrCamera> ir_;
    std::vector<DepthCamera> depth_;
    std::array<double, 4> lo_, hi_, sign_, command_sign_;
    double track_pivot_ = 0.; // the calibration's, for a controller whose FK lacks it
    bool commands_ = false, pump_ = false, running_ = false;
    int episode_ = 0;
    std::string task_, state_, problem_; // state_ "": unknown or IMU unhealthy; problem_ "": none
    uint64_t last_command_ns_ = 0;
    std_msgs::msg::String info_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr pub_joints_;
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr pub_applied_, pub_angles_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr pub_health_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_info_, pub_episode_;
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr command_sub_;
    std::unique_ptr<tf2_ros::TransformBroadcaster> chassis_;
    std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_;
    std::vector<rclcpp::CallbackGroup::SharedPtr> groups_;
    std::vector<rclcpp::TimerBase::SharedPtr> timers_;
};
} // namespace

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<Bridge>();
    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 3);
    executor.add_node(node);
    executor.spin();
    rclcpp::shutdown();
}
