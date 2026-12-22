#pragma once
#include "kaivuri/core.hpp"
#include <filesystem>
#include <string>
#include <vector>

namespace kaivuri::policy {
using Vec2 = std::array<double, 2>;
using Arm = std::array<double, 3>;    // boom, arm, bucket; or x [m], z [m], bucket angle [rad]
using Joints = std::array<double, 4>; // boom, arm, bucket, carriage pitch [rad]
constexpr double tick_s = .01;
constexpr unsigned rate_ticks = 41, sent_ticks = 61, looks = 4;

// The planar arm the controller was trained on: X forward, Z up, all joints about +Y.
struct Geometry {
    Vec2 base{};
    std::array<Vec2, 4> links{}; // to the boom, arm and bucket joints, then to the cutting edge
    double angle0 = 0;
    std::array<Vec2, 4> limits{};
    unsigned cells = 0;
    std::vector<uint8_t> collision; // one bit per boom x arm x bucket cell

    Arm pose(const Joints &q, bool pivot = false) const; // of the cutting edge or the bucket joint
    Arm twist(const Joints &q, const Arm &rates, bool pivot = false) const;
    Arm to_pivot(const Joints &q,
                 const Arm &edge) const; // the same motion seen at the bucket joint
    bool inverse(const Arm &edge, double carriage, Arm &q) const;
    bool colliding(const Arm &q) const;
    bool valid(const Arm &q, double margin) const;
};

// What the reference does: twist now, how far the arm is behind, and how the twist will change.
struct Request {
    Arm twist{}, gap{};
    std::array<Arm, looks> ahead{};
};

// The trained controller. Loading replays the training code's reference cases and throws on a
// mismatch.
class Controller {
    struct Layer {
        unsigned rows = 0, columns = 0;
        const float *weight = nullptr, *bias = nullptr;
    };
    std::vector<float> data_;
    std::vector<Layer> layers_;
    const float *mean_ = nullptr, *scale_ = nullptr;
    std::array<Vec2, 3> speeds_{};
    double speed_margin_ = 0, horizon_ = 0;
    unsigned steps_ = 0;
    Joints q_{};
    std::array<Joints, rate_ticks> rates_{}; // newest first
    std::array<Arm, sent_ticks> sent_{};
    std::vector<double> input_, output_;
    Arm admit(const Arm &pivot_twist) const;

  public:
    Geometry geometry;
    unsigned policy_ticks = 5;
    double joint_margin = 0, acceleration = 0;
    Vec2 gap_limit{};
    std::array<double, looks> lookahead{};
    std::array<double, 4> mount_pitch{};
    double carriage_zero = 0;
    std::string description; // controller.json as read

    explicit Controller(const std::filesystem::path &directory);
    // One 100 Hz measurement and the valve command sent before it; `ticks` > 1 after missed
    // periods.
    void measure(const Joints &q, const Joints &rates, const Arm &sent, uint64_t ticks = 1);
    // Valve commands in [-1, 1] for the next `policy_ticks` periods.
    Arm act(const Request &);
    // Joint angles and rates from one raw IMU sample, in the calibration used for training.
    void state(const Config &, const ImuSample &, Joints &q, Joints &rates) const;
};

enum class Motion { Sticks, Circle, Line };
const char *motion_name(Motion);
struct MotionOptions {
    double radius = .05, length = .15, speed = .04; // [m], [m/s]
    unsigned laps = 3;
};

// The moving target: a circle, a straight line there and back, or whatever the sticks ask for.
class Reference {
    const Controller &controller_;
    Motion motion_ = Motion::Sticks;
    MotionOptions options_{};
    std::array<Vec2, 3> limits_{};
    Arm start_{}, target_{}, twist_{}, goal_{};
    bool clamped_ = false;
    double heading_ = 0, time_ = 0, leg_ = 0, scale_ = 1;
    unsigned legs_ = 1, tried_ = 0;
    double travelled(double t) const;
    Arm at(double t) const;
    Arm ramped(double seconds) const;
    bool within(const Arm &edge, const Joints &q) const;

  public:
    explicit Reference(const Controller &controller) : controller_(controller) {}
    // Starts from the current pose, in the next direction with room for the motion; false if there
    // is none.
    bool begin(Motion, const MotionOptions &, const Joints &q, const std::array<Vec2, 3> &limits);
    // Sticks only: the edge twist asked for. Directions that would leave the arm's range are
    // dropped in time to brake, so the target slides along the boundary.
    void steer(const Arm &twist, const Joints &q);
    void advance(const Joints &q, uint64_t ticks = 1);
    bool clamped() const { return clamped_; }
    Request request(const Arm &pose) const;
    Arm target() const { return target_; }
    bool finished() const;
    double heading() const { return heading_; }
    double size() const;
};
Arm difference(const Arm &a, const Arm &b); // a - b with the angle wrapped
} // namespace kaivuri::policy
