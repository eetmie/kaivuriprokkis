#include "kaivuri/policy_collect.hpp"
#include <iomanip>

namespace kaivuri::policycollect {
void PolicyAttachment::begin(const std::filesystem::path &directory, const std::string &stem) {
    abort();
    path_ = directory / ("policy_control_" + stem + ".csv.partial");
    require(!std::filesystem::exists(path_), "policy output already exists");
    csv_.clear();
    csv_.open(path_);
    csv_.exceptions(std::ios::failbit | std::ios::badbit);
    csv_ << std::setprecision(9)
         << "tick,post_write_ns,control_source,active,controller,motion,run,reason,"
         << "speed_m_s,clamped,compute_us";
    for (const auto *prefix : {"q", "rate"})
        for (const auto *joint : {"boom", "arm", "bucket", "carriage"})
            csv_ << ',' << prefix << '_' << joint;
    for (const auto *prefix : {"edge", "edge_rate", "target", "target_rate", "sticks"})
        for (const auto *axis : {"x", "z", "pitch"})
            csv_ << ',' << prefix << '_' << axis;
    for (const auto *joint : collection::joint_names)
        csv_ << ",requested_" << joint;
    csv_ << '\n';
}
void PolicyAttachment::drive(const mlp::DriveSample &sample) {
    const auto &f = ring_[sample.tick % ring_.size()];
    require(f.tick == sample.tick, "missing policy telemetry for drive row");
    csv_ << f.tick << ',' << sample.post_write_ns << ',' << mlp::drive_source_name(sample.source)
         << ',' << f.active << ',' << (f.pid ? "pid" : "policy") << ','
         << policy::motion_name(f.motion) << ',' << f.run << ',' << f.reason << ',' << f.speed
         << ',' << f.clamped << ',' << f.compute_us;
    const auto values = [&](const auto &array) {
        for (double value : array)
            csv_ << ',' << value;
    };
    values(f.q);
    values(f.rates);
    for (const auto *arm : {&f.pose, &f.twist, &f.target, &f.reference_twist, &f.sticks, &f.valves})
        values(*arm);
    csv_ << '\n';
}
void PolicyAttachment::close() {
    csv_.flush();
    csv_.close();
}
void PolicyAttachment::abort() noexcept {
    csv_.exceptions(std::ios::goodbit);
    if (csv_.is_open())
        csv_.close();
}
} // namespace kaivuri::policycollect
