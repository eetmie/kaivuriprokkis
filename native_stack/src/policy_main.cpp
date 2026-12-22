#include "kaivuri/gamepad.hpp"
#include "kaivuri/policy_collect.hpp"
#include "kaivuri/pwm.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <ctime>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <unistd.h>

using namespace kaivuri;
using namespace kaivuri::policycollect;
using policy::Motion;
namespace {
constexpr uint64_t period_ns = 10000000; // 100 Hz
constexpr double max_joint_rate = 2;     // [rad/s]
constexpr double min_speed = .01, max_speed = .06, speed_step = .01;

// Edge-triggered requests and stick positions gathered from the gamepad or scripted stdin during
// one tick.
struct Input {
    bool record = false, save = false, pump = false, control = false, pid = false;
    int motion = 0, faster = 0;
    Commands manual{}; // valves, while the controller is off
    policy::Arm
        sticks{};    // edge x, z and bucket in [-1, 1], while the controller follows the sticks
    double slew = 0; // slew valve, meanwhile
};
double seconds(uint64_t ns) {
    return double(ns) / 1e9;
}
template <class T> bool any(const T &values) {
    return std::any_of(values.begin(), values.end(), [](double v) { return std::abs(v) > 1e-6; });
}
// A, X, Start, B, D-pad up, down, right, left.
std::array<bool, 8> buttons(const Pad &pad) {
    return {pad.keys[BTN_SOUTH],      pad.keys[BTN_NORTH],    pad.keys[BTN_START],
            pad.keys[BTN_EAST],       pad.keys[BTN_DPAD_UP],  pad.keys[BTN_DPAD_DOWN],
            pad.keys[BTN_DPAD_RIGHT], pad.keys[BTN_DPAD_LEFT]};
}
void read_pad(Pad &pad, std::array<bool, 8> &previous, bool slew, Input &input) {
    pad.poll_events();
    const auto keys = buttons(pad);
    const auto pressed = [&](unsigned i) { return keys[i] && !previous[i]; };
    input.record = pressed(0);
    input.pump = pressed(1);
    input.control = pressed(2);
    input.pid = pressed(3);
    input.motion = int(pressed(4)) - int(pressed(5));
    input.faster = int(pressed(6)) - int(pressed(7));
    previous = keys;
    input.manual = pad.action(slew, false);
    input.slew = slew ? -pad.axis(ABS_RX) : 0; // same direction as the left stick by hand
    // Right is away from the cabin, up is up; a full diagonal is still full speed.
    double x = pad.axis(ABS_X), z = -pad.axis(ABS_Y);
    const double size = std::max(std::hypot(x, z), 1.);
    input.sticks = {x / size, z / size, pad.axis(ABS_RZ, true) - pad.axis(ABS_Z, true)};
}
// Nonblocking line reader for scripted stdin; at most 1024 bytes per tick. Stick positions hold
// until changed.
class Script {
    std::string line_;
    Commands manual_{};
    policy::Arm sticks_{};

    void run(Input &input, Motion &motion, double &speed) {
        std::istringstream in(line_);
        std::string word;
        in >> word;
        const auto number = [&](double limit) {
            double value = 0;
            require(bool(in >> value) && std::isfinite(value) && std::abs(value) <= limit,
                    "invalid scripted value");
            return value;
        };
        if (word == "start")
            input.record = true;
        else if (word == "save")
            input.save = true;
        else if (word == "pump")
            input.pump = true;
        else if (word == "control")
            input.control = true;
        else if (word == "pid")
            input.pid = true;
        else if (word == "quit")
            stop_requested = 1;
        else if (word == "speed")
            speed = std::clamp(number(1000) / 1000, min_speed, max_speed);
        else if (word == "motion") {
            in >> word;
            require(word == "sticks" || word == "circle" || word == "line",
                    "unknown motion: " + word);
            motion = word == "sticks"   ? Motion::Sticks
                     : word == "circle" ? Motion::Circle
                                        : Motion::Line;
        } else if (word == "manual")
            for (unsigned i = 0; i < 4; ++i)
                manual_[i] = number(1);
        else if (word == "sticks")
            for (double &value : sticks_)
                value = number(1);
        else
            require(word.empty(), "unknown scripted input: " + word);
    }

  public:
    Script() {
        require(fcntl(STDIN_FILENO, F_SETFL, fcntl(STDIN_FILENO, F_GETFL) | O_NONBLOCK) >= 0,
                "cannot make scripted input nonblocking");
    }
    void poll(Input &input, Motion &motion, double &speed) {
        char c;
        for (unsigned count = 0; count < 1024 && ::read(STDIN_FILENO, &c, 1) == 1; ++count) {
            if (c != '\n') {
                line_ += c;
                continue;
            }
            run(input, motion, speed);
            line_.clear();
        }
        input.manual = manual_;
        input.slew = manual_[0];
        input.sticks = sticks_;
    }
};
// Mean speed, its unevenness and the path error of one controller run, for the console.
struct RunSummary {
    uint64_t ticks = 0;
    double error = 0, worst = 0, speed = 0, square = 0, wanted = 0;
    void add(const Frame &f) {
        const double reference = std::hypot(f.reference_twist[0], f.reference_twist[1]);
        if (reference < .9 * f.speed) // cruising only
            return;
        const auto gap = policy::difference(f.target, f.pose);
        const double miss = std::hypot(gap[0], gap[1]), v = std::hypot(f.twist[0], f.twist[1]);
        ++ticks;
        error += miss;
        worst = std::max(worst, miss);
        speed += v;
        square += v * v;
        wanted += reference;
    }
    void print() const {
        if (ticks < 100)
            return;
        const double n = double(ticks), mean = speed / n;
        const double spread = std::sqrt(std::max(0., square / n - mean * mean));
        std::ostringstream text;
        text << std::fixed << std::setprecision(1) << "[POLICY]   cruise " << n / 100
             << " s: speed " << 1000 * mean << " +/- " << 1000 * spread << " mm/s (asked "
             << 1000 * wanted / n << "), path error mean " << 1000 * error / n << ", max "
             << 1000 * worst << " mm\n";
        std::cout << text.str() << std::flush;
    }
};
int check(const policy::Controller &loaded) {
    auto controller = loaded;
    std::vector<double> times;
    for (unsigned i = 0; i < 2000; ++i) {
        const auto begin = monotonic_ns();
        controller.measure({-.5, 1.25, -.75, 1e-6 * i}, {}, {});
        controller.act({{.02, .01, .05}, {}, {}});
        times.push_back(double(monotonic_ns() - begin) / 1e6);
    }
    std::sort(times.begin(), times.end());
    std::cout << "Controller matches its training reference. One step takes "
              << times[times.size() / 2] << " ms, at most " << times.back() << " ms.\n";
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    try {
        const auto o = parse_options(argc, argv);
        policy::Controller controller(o.controller);
        if (o.check)
            return check(controller);
        const auto runtime = load_runtime(o, controller);
        const auto &robot = runtime.robot;
        const auto &hardware = robot.hardware;
        // The controller plans inside these margins; the guard only catches what gets past it.
        collection::JointGuard guard(
            robot, {controller.joint_margin / 2, controller.joint_margin / 2, .1, {1, 1, 1}});
        std::array<policy::Vec2, 3> limits;
        for (unsigned i = 0; i < 3; ++i)
            limits[i] = robot.limits[i];
        ControlLock lock(runtime_dir());
        Pwm pwm(runtime.metadata.config, !o.dry);
        const auto serial = open_serial(o.serial);
        std::unique_ptr<Pad> pad;
        std::unique_ptr<Script> script;
        if (o.scripted)
            script = std::make_unique<Script>();
        else
            pad = std::make_unique<Pad>(o.gamepad);
        auto attachment = std::make_shared<PolicyAttachment>(o.queue);
        mlp::MlpWriter writer(o.out, runtime.metadata, o.queue, attachment);
        ImuParser parser(4);
        mlp::RawCapture capture{&writer, &parser};
        parser.set_sample_sink(mlp::RawCapture::sink, &capture);
        install_stop_handlers();
        // Command index (0..5) driving each valve; 6 = none, held at zero.
        std::vector<unsigned> valve_command(hardware.valves.size(), 6);
        for (unsigned i = 0; i < hardware.valves.size(); ++i)
            for (unsigned j = 0; j < 6; ++j)
                if (hardware.valves[i].name == command_names[j])
                    valve_command[i] = j;
        policy::Reference reference(controller);
        auto options = o.motion;
        Motion motion = Motion::Sticks;
        std::array<collection::Pid, 3> pids;
        for (unsigned i = 0; i < 3; ++i)
            pids[i] = collection::Pid(robot.gains[i]);
        bool active = false, use_pid = false, pump = false, input_valid = true;
        // The sticks change meaning when the controller starts or stops, so they drive valves only
        // once centered.
        bool released = true;
        const char *stopped = nullptr; // why the controller stopped in this tick
        std::array<bool, 8> previous{};
        if (pad)
            previous = buttons(*pad);
        std::array<RampState, 8> ramps{};
        std::array<uint8_t, 8192> bytes{};
        policy::Arm sent{}, valves{}, reference_twist{};
        RunSummary summary;
        uint64_t tick = 0, missed = 0, first = monotonic_ns(), next = first, record_begin = 0,
                 run = 0, step = 0, clamped_until = 0, elapsed = 1;
        const auto pause = [&](const char *why, bool takeover = false) {
            if (active) {
                std::cout << "[POLICY] Controller off: " << why << '\n' << std::flush;
                summary.print();
                released = takeover;
                stopped = why;
            }
            active = false;
            valves = {};
        };
        const auto finish = [&](bool complete) {
            pause("recording ended");
            pump = false;
            capture.recording = false;
            writer.finish(complete);
        };
        const auto begin = [&] {
            if (!writer.start())
                return;
            capture.failed = false;
            capture.recording = true;
            capture.epoch = parser.sample().epoch;
            capture.last_raw = 0;
            record_begin = monotonic_ns();
            if (parser.sample().valid)
                capture.packet(parser.sample());
        };
        const auto announce = [&] {
            std::cout << "[POLICY] " << policy::motion_name(motion) << " at "
                      << std::lround(1000 * options.speed) << " mm/s, "
                      << (use_pid ? "PID" : "trained controller") << '\n'
                      << std::flush;
        };
        std::cout << "Policy collector: 100 Hz, PWM " << (o.dry ? "DRY" : "LIVE")
                  << "; A=record/save X=pump Start=controller B=PID D-pad=motion and speed\n";
        announce();
        if (o.record_on_start)
            begin();
        try {
            while (!stop_requested) {
                const auto start_ns = monotonic_ns();
                if (o.duration > 0 && seconds(start_ns - first) >= o.duration)
                    break;
                for (size_t total = 0; total < bytes.size();) {
                    const auto n = ::read(serial.get(), bytes.data(),
                                          std::min(o.read_chunk, bytes.size() - total));
                    if (n <= 0) {
                        require(n == 0 || errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR,
                                "serial read failed");
                        break;
                    }
                    parser.feed(bytes.data(), size_t(n), seconds(monotonic_ns()));
                    total += size_t(n);
                }
                Input input;
                const auto selected = motion;
                const double speed = options.speed;
                stopped = nullptr;
                if (pad && input_valid) {
                    try {
                        read_pad(*pad, previous, o.slew, input);
                    } catch (const std::exception &e) {
                        input_valid = false;
                        input = {};
                        pump = false;
                        std::cerr << "[POLICY] " << e.what() << "; valves centered, pump off\n";
                    }
                }
                if (script)
                    script->poll(input, motion, options.speed);
                if (stop_requested)
                    break;
                if (input.motion)
                    motion = Motion((int(motion) + input.motion + 3) % 3);
                if (input.faster)
                    options.speed =
                        std::clamp(options.speed + input.faster * speed_step, min_speed, max_speed);
                if (input.pid)
                    use_pid = !use_pid;
                if (motion != selected || options.speed != speed || input.pid) {
                    // Circles and lines are planned at their start; the sticks take changes at
                    // once.
                    if (active && (motion != selected || motion != Motion::Sticks))
                        pause("settings changed; Start begins again");
                    for (auto &pid : pids)
                        pid.reset();
                    step = 0;
                    announce();
                }
                if (capture.reset) {
                    capture.reset = false;
                    pause("IMU restarted");
                    pump = false;
                    record_begin = monotonic_ns();
                }
                require(!capture.failed && writer.state() != mlp::WriterState::Failed,
                        "recording failed; incomplete strip retained, restart the collector");
                if (input.save || (input.record && capture.recording) ||
                    (capture.recording &&
                     seconds(monotonic_ns() - record_begin) >= o.record_seconds))
                    finish(true);
                else if (input.record)
                    begin();
                if (input.pump)
                    pump = !pump;

                // Measure. The controller's histories run on in every state, so it can start at any
                // time.
                const double now = seconds(monotonic_ns());
                const auto imu = parser.sample();
                const bool fresh = imu.valid && !parser.firmware_blocked && now >= imu.received &&
                                   now - imu.received <= .03;
                std::array<double, 4> angles{};
                policy::Joints q{}, rates{};
                if (fresh) {
                    angles = joint_angles(hardware, imu.quats);
                    controller.state(hardware, imu, q, rates);
                    controller.measure(q, rates, sent, elapsed);
                }
                const policy::Arm arm{q[0], q[1], q[2]}, arm_rates{rates[0], rates[1], rates[2]};
                const auto pose = controller.geometry.pose(q);

                // Start or stop the controller.
                const bool ready = fresh && input_valid && capture.recording && pump;
                if (input.control && active)
                    pause("Start pressed");
                else if (input.control &&
                         (!ready || (motion != Motion::Sticks && any(input.manual))))
                    std::cout << "[POLICY] Start needs a recording (A), the pump (X), live IMUs "
                                 "and centered sticks\n"
                              << std::flush;
                else if (input.control && !reference.begin(motion, options, q, limits))
                    std::cout << "[POLICY] No room for a " << policy::motion_name(motion)
                              << " from here; move the arm toward the middle of its range\n"
                              << std::flush;
                else if (input.control) {
                    active = true;
                    released = false;
                    step = 0;
                    summary = {};
                    for (auto &pid : pids)
                        pid.reset();
                    std::cout << "[POLICY] Run " << ++run << ": " << policy::motion_name(motion);
                    if (motion != Motion::Sticks)
                        std::cout << ", " << std::lround(1000 * reference.size())
                                  << " mm, direction "
                                  << std::lround(reference.heading() * 180 / pi) << " deg";
                    std::cout << '\n' << std::flush;
                }
                if (active) {
                    const auto gap = policy::difference(reference.target(), pose);
                    if (!ready)
                        pause(!fresh         ? "no fresh IMU data"
                              : !input_valid ? "gamepad lost"
                                             : "pump off");
                    else if (motion != Motion::Sticks && any(input.manual))
                        pause("sticks moved", true);
                    else if (std::hypot(gap[0], gap[1]) > o.max_error ||
                             std::abs(gap[2]) > o.max_angle)
                        pause("too far behind the target");
                    else if (std::abs(rates[0]) > max_joint_rate ||
                             std::abs(rates[1]) > max_joint_rate ||
                             std::abs(rates[2]) > max_joint_rate)
                        pause("a joint moves too fast");
                    else if (reference.finished())
                        pause("done");
                }

                // Drive: the controller, or the sticks straight to the valves.
                const auto step_begin = monotonic_ns();
                const bool steering = active && motion == Motion::Sticks;
                if (active) {
                    if (steering)
                        reference.steer({options.speed * input.sticks[0],
                                         options.speed * input.sticks[1],
                                         o.pitch_rate * input.sticks[2]},
                                        q);
                    if (reference.clamped()) {
                        if (tick > clamped_until)
                            std::cout << "[POLICY] Edge of the arm's range\n" << std::flush;
                        clamped_until = tick + 100; // once per push against it
                    }
                    if (step % controller.policy_ticks < elapsed || step == 0) {
                        const auto request = reference.request(pose);
                        reference_twist = request.twist;
                        if (!use_pid)
                            valves = controller.act(request);
                    }
                    policy::Arm goal;
                    if (use_pid && controller.geometry.inverse(reference.target(), q[3], goal))
                        for (unsigned i = 0; i < 3; ++i)
                            valves[i] =
                                pids[i].compute(goal[i], arm[i], policy::tick_s * double(elapsed));
                }
                Commands manual{}, assist{}, command{};
                if (active) {
                    std::copy(valves.begin(), valves.end(), assist.begin() + 1);
                    released = released || input.slew == 0;
                    if (steering && released)
                        manual[0] = command[0] = input.slew;
                } else if (input_valid) {
                    released = released || !any(input.manual);
                    if (released)
                        manual = command = input.manual;
                }
                collection::GuardResult guarded;
                if (active) {
                    guarded = guard.apply(arm, arm_rates, valves, fresh);
                    std::copy(guarded.command.begin(), guarded.command.end(), command.begin() + 1);
                }
                Frame frame;
                frame.tick = tick;
                frame.run = run;
                frame.active = active;
                frame.pid = use_pid;
                frame.clamped = active && reference.clamped();
                frame.motion = motion;
                frame.reason = active ? "running" : stopped ? stopped : "idle";
                frame.speed = options.speed;
                frame.q = q;
                frame.rates = rates;
                frame.pose = pose;
                frame.twist = controller.geometry.twist(q, arm_rates);
                frame.target = active ? reference.target() : pose;
                frame.sticks = input.sticks;
                frame.valves = valves;
                if (!fresh) { // no data, rather than a made-up pose
                    frame.q.fill(NAN);
                    frame.rates.fill(NAN);
                    for (auto *values : {&frame.pose, &frame.twist, &frame.target})
                        values->fill(NAN);
                }
                if (active) {
                    frame.reference_twist = reference_twist;
                    summary.add(frame);
                    reference.advance(q);
                    ++step;
                }
                frame.compute_us = double(monotonic_ns() - step_begin) / 1e3;

                const auto computed = monotonic_ns();
                for (unsigned i = 0; i < hardware.valves.size(); ++i) {
                    const auto &v = hardware.valves[i];
                    const unsigned index = valve_command[i];
                    const double value = index < 6 ? command[index] : 0;
                    pwm.pulses[v.channel] =
                        active && index >= 1 && index <= 3
                            ? collection::guarded_valve_pulse(v, value, guarded.limited[index - 1],
                                                              seconds(computed), ramps[i])
                            : valve_pulse(v, value, seconds(computed), ramps[i]);
                }
                pwm.pulses[hardware.pump_channel] = pump ? hardware.pump_run : hardware.pump_min;
                pwm.flush();
                const auto written = monotonic_ns();
                std::copy_n(command.begin() + 1, 3, sent.begin());
                if (capture.recording) {
                    mlp::Record record;
                    record.kind = mlp::RecordKind::Drive;
                    auto &s = record.sample;
                    s.imu = imu;
                    s.manual = manual;
                    s.assist = assist;
                    s.command = command;
                    for (unsigned j = 0; j < 6; ++j)
                        s.constraint[j] = command[j] - manual[j] - assist[j];
                    s.angles = angles;
                    s.pulses = pwm.pulses;
                    s.tick = tick;
                    s.scheduled_ns = next;
                    s.start_ns = start_ns;
                    s.post_write_ns = written;
                    s.missed_periods = missed;
                    s.command_age_s = seconds(written - computed);
                    s.state_age_s =
                        imu.valid ? std::max(0., seconds(written) - imu.received) : INFINITY;
                    s.imu_valid = fresh && s.state_age_s <= .03;
                    s.input_valid = input_valid;
                    s.write_ok = true;
                    s.pump_on = pump;
                    s.controller_valid = true;
                    s.source = active        ? mlp::DriveSource::Controller
                               : any(manual) ? mlp::DriveSource::Manual
                                             : mlp::DriveSource::Idle;
                    s.checksum_errors = parser.checksum_errors;
                    s.invalid_frames = parser.invalid_frames;
                    s.resets = parser.resets;
                    attachment->push(frame);
                    if (!writer.push(record))
                        capture.failed = true;
                    require(!capture.failed, "recording queue failed; incomplete strip retained");
                }
                ++tick;
                next += period_ns;
                elapsed = 1;
                const auto end = monotonic_ns();
                if (end >= next) {
                    const auto skipped = (end - next) / period_ns + 1;
                    missed += skipped;
                    tick += skipped;
                    next += skipped * period_ns;
                    elapsed += skipped;
                }
                if (active && elapsed > 1) { // the reference and the policy keep real time
                    reference.advance(q, elapsed - 1);
                    step += elapsed - 1;
                }
                timespec wake{time_t(next / 1000000000), long(next % 1000000000)};
                while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &wake, nullptr) == EINTR &&
                       !stop_requested) {
                }
            }
            pwm.neutral();
            finish(!capture.failed);
            writer.shutdown();
        } catch (...) {
            try {
                pwm.neutral();
            } catch (...) {
            }
            finish(false);
            writer.shutdown();
            throw;
        }
        std::cout << "[POLICY] Finished: runs=" << run << " ticks=" << tick << " missed=" << missed
                  << " dropped=" << writer.dropped() << " queue_high_water=" << writer.high_water()
                  << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Policy collector: " << e.what() << '\n';
        return 1;
    }
}
