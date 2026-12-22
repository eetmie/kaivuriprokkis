#pragma once
#include "kaivuri/ik_collection.hpp"
#include "kaivuri/mlp_record.hpp"
#include "kaivuri/policy.hpp"
#include <fstream>

namespace kaivuri::policycollect {
struct AppOptions {
    std::filesystem::path profile, controller, out, serial;
    std::string gamepad, suffix;
    bool dry = false, scripted = false, record_on_start = false, slew = false, check = false;
    double duration = 0, record_seconds = 600, pitch_rate = .2, max_error = .03,
           max_angle = pi / 12;
    size_t queue = 4096, read_chunk = 512;
    policy::MotionOptions motion;
};
struct Runtime {
    collection::Robot robot;
    mlp::RecordingMetadata metadata;
};
AppOptions parse_options(int argc, char **argv);
Runtime load_runtime(const AppOptions &, const policy::Controller &);

// What the controller did in one 100 Hz tick, next to the shared drive row.
struct Frame {
    uint64_t tick = UINT64_MAX, run = 0;
    bool active = false, pid = false, clamped = false;
    policy::Motion motion = policy::Motion::Sticks;
    const char *reason = "idle";
    double speed = 0, compute_us = 0;
    policy::Joints q{}, rates{};
    policy::Arm pose{}, twist{}, target{}, reference_twist{}, sticks{}, valves{};
};

// Writes policy_control_<recording>.csv, one row per drive row. Frames wait in a ring larger than
// the shared writer's queue, whose release/acquire hand-over also covers them.
class PolicyAttachment final : public mlp::RecordingAttachment {
    std::vector<Frame> ring_;
    std::ofstream csv_;
    std::filesystem::path path_;

  public:
    explicit PolicyAttachment(size_t queue) : ring_(4 * queue) {}
    void push(const Frame &frame) { ring_[frame.tick % ring_.size()] = frame; }
    void begin(const std::filesystem::path &, const std::string &) override;
    void drive(const mlp::DriveSample &) override;
    void close() override;
    void abort() noexcept override;
    std::vector<std::filesystem::path> paths() const override { return {path_}; }
};
} // namespace kaivuri::policycollect
