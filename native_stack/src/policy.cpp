#include "kaivuri/policy.hpp"
#include "kaivuri/util.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <yaml-cpp/yaml.h>

namespace kaivuri::policy {
namespace {
constexpr double pause_s = .5;             // at each end of a line
constexpr double lead_s = .5;              // hold before a motion starts
Vec2 turned(double angle, const Vec2 &v) { // about +Y
    const double c = std::cos(angle), s = std::sin(angle);
    return {c * v[0] + s * v[1], c * v[1] - s * v[0]};
}
double length(double x, double z) {
    return std::hypot(x, z);
}
} // namespace

Arm difference(const Arm &a, const Arm &b) {
    return {a[0] - b[0], a[1] - b[1], wrap(a[2] - b[2])};
}
const char *motion_name(Motion motion) {
    return motion == Motion::Sticks ? "sticks" : motion == Motion::Circle ? "circle" : "line";
}

// ---- Geometry
// ------------------------------------------------------------------------------------------------------
Arm Geometry::pose(const Joints &q, bool pivot) const {
    double angle = q[3];
    Vec2 p = base;
    for (unsigned i = 0; i < 4; ++i) {
        if (i > 0)
            angle += q[i - 1];
        if (i == 3 && pivot)
            break;
        const auto step = turned(angle, links[i]);
        p = {p[0] + step[0], p[1] + step[1]};
    }
    return {p[0], p[1], wrap(q[0] + q[1] + q[2] + q[3] + angle0)};
}
Arm Geometry::twist(const Joints &q, const Arm &rates, bool pivot) const {
    // Each link's end moves with the summed rates of the joints before it.
    double angle = q[3], rate = 0;
    Arm out{};
    for (unsigned i = 1; i < (pivot ? 3u : 4u); ++i) {
        angle += q[i - 1];
        rate += rates[i - 1];
        const auto step = turned(angle, links[i]);
        out[0] += rate * step[1];
        out[1] -= rate * step[0];
    }
    out[2] = rates[0] + rates[1] + rates[2];
    return out;
}
Arm Geometry::to_pivot(const Joints &q, const Arm &edge) const {
    const auto offset = turned(q[0] + q[1] + q[2] + q[3], links[3]);
    return {edge[0] - edge[2] * offset[1], edge[1] + edge[2] * offset[0], edge[2]};
}
bool Geometry::inverse(const Arm &edge, double carriage, Arm &q) const {
    const double total = edge[2] - angle0;
    const auto tip = turned(total, links[3]), first = turned(carriage, links[0]);
    const Vec2 d{edge[0] - tip[0] - base[0] - first[0], edge[1] - tip[1] - base[1] - first[1]};
    const auto &a = links[1], &b = links[2];
    const double la = length(a[0], a[1]), lb = length(b[0], b[1]);
    const double cosine = (d[0] * d[0] + d[1] * d[1] - la * la - lb * lb) / (2 * la * lb);
    if (!(std::abs(cosine) <= 1))
        return false;
    // Angle of a vector in the sense of `turned`: it grows from +X toward -Z.
    const auto direction = [](const Vec2 &v) { return std::atan2(-v[1], v[0]); };
    for (double sign : {1., -1.}) {
        q[1] = wrap(sign * std::acos(cosine) + direction(a) - direction(b));
        const auto bent = turned(q[1], b);
        q[0] = wrap(direction(d) - direction({a[0] + bent[0], a[1] + bent[1]}) - carriage);
        q[2] = wrap(total - carriage - q[0] - q[1]);
        if (valid(q, 0))
            return true;
    }
    return false;
}
bool Geometry::colliding(const Arm &q) const {
    size_t index = 0;
    for (unsigned i = 0; i < 3; ++i) {
        const double at = (q[i] - limits[i][0]) / (limits[i][1] - limits[i][0]) * (cells - 1);
        index = index * cells + size_t(std::clamp(std::nearbyint(at), 0., double(cells - 1)));
    }
    return collision[index / 8] >> (index % 8) & 1;
}
bool Geometry::valid(const Arm &q, double margin) const {
    for (unsigned i = 0; i < 3; ++i)
        if (!(q[i] >= limits[i][0] + margin && q[i] <= limits[i][1] - margin))
            return false;
    return !colliding(q);
}

// ---- Controller
// ----------------------------------------------------------------------------------------------------
Controller::Controller(const std::filesystem::path &directory)
    : description(read_file(directory / "controller.json")) {
    const auto y = YAML::Load(description); // JSON is YAML
    require(y["format"].as<std::string>() == "hydraulic-controller-v1",
            "unsupported controller format");
    const auto binary = read_file(directory / "controller.bin");
    require(sha256_hex(binary.data(), binary.size()) == y["binary_sha256"].as<std::string>(),
            "controller.bin does not belong to controller.json");
    const size_t floats = y["floats"].as<size_t>();
    geometry.cells = y["collision_cells"].as<unsigned>();
    const size_t grid = (size_t(geometry.cells) * geometry.cells * geometry.cells + 7) / 8;
    require(geometry.cells > 1 && binary.size() == floats * 4 + grid,
            "controller.bin has the wrong size");
    data_.resize(floats);
    std::memcpy(data_.data(), binary.data(), floats * 4);
    geometry.collision.assign(binary.begin() + long(floats * 4), binary.end());
    const auto array = [&](const std::string &name, std::vector<size_t> shape) -> const float * {
        const auto a = y["arrays"][name];
        require(bool(a) && a["shape"].as<std::vector<size_t>>() == shape,
                "controller array " + name);
        size_t count = 1;
        for (size_t n : shape)
            count *= n;
        const auto offset = a["offset"].as<size_t>();
        require(offset + count <= floats, "controller array " + name + " is out of range");
        return data_.data() + offset;
    };
    const auto g = y["geometry"], limiter = y["governor"], sensors = y["sensors"];
    geometry.base = g["base"].as<Vec2>();
    geometry.links = g["links"].as<std::array<Vec2, 4>>();
    geometry.angle0 = g["angle0"].as<double>();
    geometry.limits = g["limits"].as<std::array<Vec2, 4>>();
    speeds_ = limiter["joint_speeds"].as<std::array<Vec2, 3>>();
    speed_margin_ = limiter["margin"].as<double>();
    joint_margin = limiter["joint_margin"].as<double>();
    horizon_ = limiter["lookahead_s"].as<double>();
    steps_ = limiter["steps"].as<unsigned>();
    policy_ticks = y["policy_ticks"].as<unsigned>();
    acceleration = y["acceleration"].as<double>();
    gap_limit = y["gap_limit"].as<Vec2>();
    lookahead = y["lookahead_s"].as<std::array<double, looks>>();
    mount_pitch = sensors["mount_pitch_rad"].as<std::array<double, 4>>();
    carriage_zero = sensors["carriage_pitch_zero_rad"].as<double>();
    require(y["tick_s"].as<double>() == tick_s && policy_ticks > 0 && steps_ > 0 &&
                acceleration > 0,
            "unsupported controller timing");
    const unsigned inputs = 4 + 4 * 21 + 3 * 21 + 13 + 3 * looks;
    mean_ = array("input_mean", {inputs});
    scale_ = array("input_scale", {inputs});
    unsigned width = inputs;
    const auto layers = y["layers"].as<unsigned>();
    for (unsigned i = 0; i < layers; ++i) {
        const auto rows = i + 1 == layers
                              ? 3u
                              : y["arrays"]["bias" + std::to_string(i)]["shape"][0].as<unsigned>();
        const auto n = std::to_string(i);
        layers_.push_back(
            {rows, width, array("weight" + n, {rows, width}), array("bias" + n, {rows})});
        width = rows;
    }
    require(width == 3, "the controller must have three outputs");

    // Replay the reference cases of the training code.
    const auto count = y["arrays"]["case_q"]["shape"][0].as<size_t>();
    require(count > 0, "the controller has no reference cases");
    const float *q = array("case_q", {count, 4}),
                *rates = array("case_rates", {count, rate_ticks, 4}),
                *sent = array("case_sent", {count, sent_ticks, 3}),
                *twist = array("case_twist", {count, 3}), *gap = array("case_gap", {count, 3}),
                *ahead = array("case_ahead", {count, looks, 3}),
                *pose = array("case_pose", {count, 3}), *valves = array("case_valves", {count, 3});
    for (size_t n = 0; n < count; ++n) {
        Joints joints;
        std::copy_n(q + 4 * n, 4, joints.begin());
        for (unsigned k = sent_ticks; k-- > 0;) { // oldest first
            Joints v{};
            Arm u;
            if (k < rate_ticks)
                std::copy_n(rates + 4 * (rate_ticks * n + k), 4, v.begin());
            std::copy_n(sent + 3 * (sent_ticks * n + k), 3, u.begin());
            measure(joints, v, u);
        }
        Request r;
        std::copy_n(twist + 3 * n, 3, r.twist.begin());
        std::copy_n(gap + 3 * n, 3, r.gap.begin());
        for (unsigned k = 0; k < looks; ++k)
            std::copy_n(ahead + 3 * (looks * n + k), 3, r.ahead[k].begin());
        const auto edge = geometry.pose(joints);
        const auto output = act(r);
        Arm solved{};
        const bool found = geometry.inverse(edge, joints[3], solved);
        for (unsigned i = 0; i < 3; ++i) {
            require(std::abs(edge[i] - pose[3 * n + i]) < 1e-5,
                    "arm geometry differs from training");
            require(std::abs(output[i] - valves[3 * n + i]) < 1e-3,
                    "controller output differs from training");
            require(found && std::abs(solved[i] - joints[i]) < 1e-6,
                    "inverse kinematics check failed");
        }
    }
    q_ = {};
    rates_ = {};
    sent_ = {};
}
void Controller::measure(const Joints &q, const Joints &rates, const Arm &sent, uint64_t ticks) {
    q_ = q;
    const auto push = [](auto &history, const auto &newest, size_t n) {
        n = std::min(n, history.size());
        std::move_backward(history.begin(), history.end() - long(n), history.end());
        std::fill_n(history.begin(), n, newest);
    };
    push(rates_, rates, ticks);
    push(sent_, sent, ticks);
}
Arm Controller::admit(const Arm &wanted) const {
    // The pivot's Jacobian columns are the motions of unit boom and arm rates.
    const auto boom = geometry.twist(q_, {1, 0, 0}, true),
               arm = geometry.twist(q_, {0, 1, 0}, true);
    const double determinant = boom[0] * arm[1] - arm[0] * boom[1];
    const double inverse = determinant / (determinant * determinant + 1e-6);
    Arm rates{inverse * (arm[1] * wanted[0] - arm[0] * wanted[1]),
              inverse * (boom[0] * wanted[1] - boom[1] * wanted[0]), 0};
    rates[2] = wanted[2] - rates[0] - rates[1];
    double scale = 1;
    for (unsigned i = 0; i < 3; ++i)
        scale = std::min(scale, speeds_[i][rates[i] < 0 ? 0 : 1] * speed_margin_ /
                                    std::max(std::abs(rates[i]), 1e-9));
    for (unsigned i = 0; i < 3; ++i) {
        const double soon = q_[i] + .25 * rates_[0][i];
        const double low = std::min(0., (geometry.limits[i][0] + joint_margin - soon) / horizon_);
        const double high = std::max(0., (geometry.limits[i][1] - joint_margin - soon) / horizon_);
        rates[i] = std::max(std::min(rates[i] * scale, high), low);
    }
    // Slow down as far as needed to stay clear of the machine itself; standing still is always
    // allowed.
    double share = 0;
    for (unsigned k = 0; k < steps_; ++k) {
        const double candidate = 1 - double(k) / steps_;
        Arm later;
        for (unsigned i = 0; i < 3; ++i)
            later[i] = q_[i] + horizon_ * candidate * rates[i];
        if (!geometry.colliding(later)) {
            share = candidate;
            break;
        }
    }
    return geometry.twist(q_, {rates[0] * share, rates[1] * share, rates[2] * share}, true);
}
Arm Controller::act(const Request &r) {
    const auto command = admit(geometry.to_pivot(q_, r.twist));
    auto gap = geometry.to_pivot(q_, r.gap);
    const double shorten = std::min(1., gap_limit[0] / std::max(length(gap[0], gap[1]), 1e-9));
    gap = {gap[0] * shorten, gap[1] * shorten, std::clamp(gap[2], -gap_limit[1], gap_limit[1])};
    const auto pose = geometry.pose(q_, true),
               moving = geometry.twist(q_, {rates_[0][0], rates_[0][1], rates_[0][2]}, true);
    input_.clear();
    const auto add = [&](const auto &values) {
        input_.insert(input_.end(), values.begin(), values.end());
    };
    add(q_);
    for (unsigned k = 0; k < rate_ticks; k += 2)
        add(rates_[k]);
    for (unsigned k = 0; k < sent_ticks; k += 3)
        add(sent_[k]);
    add(std::array<double, 4>{pose[0], pose[1], std::sin(pose[2]), std::cos(pose[2])});
    add(moving);
    add(command);
    add(gap);
    for (const auto &look : r.ahead)
        add(look);
    for (size_t i = 0; i < input_.size(); ++i)
        input_[i] = (input_[i] - mean_[i]) / scale_[i];
    for (const auto &layer : layers_) {
        output_.assign(layer.rows, 0);
        for (unsigned i = 0; i < layer.rows; ++i) {
            double sum = layer.bias[i];
            for (unsigned j = 0; j < layer.columns; ++j)
                sum += double(layer.weight[size_t(i) * layer.columns + j]) * input_[j];
            const bool last = &layer == &layers_.back();
            output_[i] = last ? std::tanh(sum) : sum > 0 ? sum : std::expm1(sum); // ELU inside
        }
        input_.swap(output_);
    }
    return {input_[0], input_[1], input_[2]};
}
void Controller::state(const Config &config, const ImuSample &imu, Joints &q, Joints &rates) const {
    std::array<double, 4> pitch, rate;
    for (unsigned i = 0; i < 4; ++i) { // base, boom, arm, bucket
        const auto &a = imu.quats[config.joints[i].sensor];
        const double n = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3]);
        const double w = a[0] / n, x = a[1] / n, y = a[2] / n, z = a[3] / n;
        pitch[i] = std::atan2(-2 * (x * z - w * y), 1 - 2 * (x * x + y * y)) - mount_pitch[i];
        rate[i] = imu.motion[config.joints[i].sensor][1] * pi / 180;
    }
    for (unsigned i = 0; i < 3; ++i) {
        q[i] = wrap(pitch[i + 1] - pitch[i]);
        rates[i] = rate[i + 1] - rate[i];
    }
    q[3] = pitch[0] - carriage_zero;
    rates[3] = rate[0];
}

// ---- Reference
// -----------------------------------------------------------------------------------------------------
double Reference::size() const {
    return scale_ * (motion_ == Motion::Circle ? options_.radius : options_.length);
}
double Reference::travelled(double t) const {
    // Trapezoidal speed over one leg.
    const double accel = controller_.acceleration;
    const double ramp = std::min(options_.speed / accel, std::sqrt(leg_ / accel)),
                 peak = ramp * accel;
    const double end = leg_ / peak + ramp;
    if (t <= 0)
        return 0;
    if (t >= end)
        return leg_;
    if (t < ramp)
        return .5 * accel * t * t;
    if (t < end - ramp)
        return peak * (t - .5 * ramp);
    return leg_ - .5 * accel * (end - t) * (end - t);
}
Arm Reference::at(double t) const {
    t -= lead_s;
    if (motion_ == Motion::Circle) {
        const double r = size(), phase = travelled(t) / r;
        return {start_[0] + r * (std::cos(heading_) - std::cos(phase + heading_)),
                start_[1] + r * (std::sin(heading_) - std::sin(phase + heading_)), start_[2]};
    }
    const double accel = controller_.acceleration,
                 ramp = std::min(options_.speed / accel, std::sqrt(leg_ / accel));
    const double period = leg_ / (ramp * accel) + ramp + pause_s;
    const double leg = std::clamp(std::floor(t / period), 0., double(legs_ - 1));
    double along = travelled(t - leg * period);
    if (int(leg) % 2)
        along = leg_ - along;
    return {start_[0] + along * std::cos(heading_), start_[1] + along * std::sin(heading_),
            start_[2]};
}
bool Reference::finished() const {
    if (motion_ == Motion::Sticks)
        return false;
    const double accel = controller_.acceleration,
                 ramp = std::min(options_.speed / accel, std::sqrt(leg_ / accel));
    return time_ >= lead_s + legs_ * (leg_ / (ramp * accel) + ramp + pause_s) + pause_s;
}
bool Reference::begin(Motion motion, const MotionOptions &options, const Joints &q,
                      const std::array<Vec2, 3> &limits) {
    const auto &geometry = controller_.geometry;
    motion_ = motion;
    options_ = options;
    limits_ = limits;
    clamped_ = false;
    start_ = target_ = geometry.pose(q);
    twist_ = goal_ = {};
    time_ = 0;
    if (motion == Motion::Sticks)
        return true;
    const auto reachable = [&](const Arm &edge) {
        Arm joints;
        for (double carriage : {q[3] - .03, q[3], q[3] + .03}) { // it rocks a little under way
            if (!geometry.inverse(edge, carriage, joints) ||
                !geometry.valid(joints, controller_.joint_margin))
                return false;
            for (unsigned i = 0; i < 3; ++i)
                if (joints[i] < limits[i][0] || joints[i] > limits[i][1])
                    return false;
        }
        return true;
    };
    // Every start uses the next direction, so repeated runs cover different paths.
    for (double scale : {1., .75, .5})
        for (unsigned k = 0; k < 8; ++k) {
            const unsigned direction = (tried_ + k) % 8;
            scale_ = scale;
            // 0, 90, 180, 270, 45, 135, ... degrees
            heading_ = pi / 2 * (direction % 4) + (direction >= 4 ? pi / 4 : 0);
            bool room = true;
            for (unsigned i = 0; room && i <= 64; ++i) {
                const double part = i / 64., r = size();
                room = reachable(motion == Motion::Circle
                                     ? Arm{start_[0] + r * (std::cos(heading_) -
                                                            std::cos(2 * pi * part + heading_)),
                                           start_[1] + r * (std::sin(heading_) -
                                                            std::sin(2 * pi * part + heading_)),
                                           start_[2]}
                                     : Arm{start_[0] + r * part * std::cos(heading_),
                                           start_[1] + r * part * std::sin(heading_), start_[2]});
            }
            if (!room)
                continue;
            tried_ = direction + 1;
            leg_ = motion == Motion::Circle ? 2 * pi * size() * options.laps : size();
            legs_ = motion == Motion::Circle ? 1 : 2 * options.laps;
            return true;
        }
    return false;
}
Arm Reference::ramped(double seconds) const {
    const double change = controller_.acceleration * seconds;
    const double x = goal_[0] - twist_[0], z = goal_[1] - twist_[1];
    const double share = std::min(1., change / std::max(length(x, z), 1e-9));
    return {twist_[0] + share * x, twist_[1] + share * z,
            twist_[2] +
                std::clamp(goal_[2] - twist_[2], -seconds, seconds)}; // 1 rad/s^2, as in training
}
bool Reference::within(const Arm &edge, const Joints &q) const {
    const auto &geometry = controller_.geometry;
    const Arm now{q[0], q[1], q[2]};
    Arm joints;
    if (!geometry.inverse(edge, q[3], joints) ||
        (geometry.colliding(joints) && !geometry.colliding(now)))
        return false;
    for (unsigned i = 0; i < 3; ++i) {
        // An arm already past the margin may stay there and move back, not further out.
        const double low =
            std::max(limits_[i][0], geometry.limits[i][0]) + controller_.joint_margin;
        const double high =
            std::min(limits_[i][1], geometry.limits[i][1]) - controller_.joint_margin;
        if (joints[i] < std::min(low, now[i]) || joints[i] > std::max(high, now[i]))
            return false;
    }
    return true;
}
void Reference::steer(const Arm &wanted, const Joints &q) {
    // All directions, then without the bucket, without Z, without X, then one at a time.
    constexpr bool keep[][3]{{1, 1, 1}, {1, 1, 0}, {1, 0, 1}, {0, 1, 1},
                             {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const double dt = tick_s * controller_.policy_ticks;
    clamped_ = false;
    for (const auto &use : keep) {
        for (unsigned i = 0; i < 3; ++i)
            goal_[i] = use[i] ? wanted[i] : 0;
        // Where the target comes to rest when it moves on like this for one more step and then
        // brakes.
        const auto moving = ramped(dt);
        const double stop = dt + length(moving[0], moving[1]) / (2 * controller_.acceleration);
        const Arm rest{target_[0] + stop * moving[0], target_[1] + stop * moving[1],
                       target_[2] + moving[2] * (dt + std::abs(moving[2]) / 2)};
        if (within(rest, q))
            return;
        clamped_ = true;
    }
    goal_ = {};
}
void Reference::advance(const Joints &q, uint64_t ticks) {
    const double dt = tick_s * double(ticks);
    time_ += dt;
    if (motion_ != Motion::Sticks) {
        target_ = at(time_);
        return;
    }
    twist_ = ramped(dt);
    auto next = target_;
    for (unsigned i = 0; i < 3; ++i)
        next[i] += twist_[i] * dt;
    if (within(next, q) || !within(target_, q))
        target_ = next;
    else
        twist_ = {};
    // The target waits for an arm that cannot follow.
    const auto pose = controller_.geometry.pose(q);
    const auto gap = difference(target_, pose);
    const double keep =
        std::min(1., controller_.gap_limit[0] / std::max(length(gap[0], gap[1]), 1e-9));
    target_ = {pose[0] + keep * gap[0], pose[1] + keep * gap[1],
               pose[2] + std::clamp(gap[2], -controller_.gap_limit[1], controller_.gap_limit[1])};
}
Request Reference::request(const Arm &pose) const {
    const double dt = tick_s * controller_.policy_ticks;
    const auto twist = [&](double later) {
        if (motion_ == Motion::Sticks)
            return ramped(later + dt / 2);
        auto change = difference(at(time_ + later + dt), at(time_ + later));
        for (double &value : change)
            value /= dt;
        return change;
    };
    Request r;
    r.twist = twist(0);
    r.gap = difference(target_, pose);
    for (unsigned k = 0; k < looks; ++k) {
        r.ahead[k] = twist(controller_.lookahead[k]);
        for (unsigned i = 0; i < 3; ++i)
            r.ahead[k][i] -= r.twist[i];
    }
    return r;
}
} // namespace kaivuri::policy
