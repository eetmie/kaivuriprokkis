#include "kaivuri/policy_collect.hpp"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <unistd.h>

namespace kaivuri::policycollect {
namespace fs = std::filesystem;
namespace {
constexpr const char *usage =
    "kaivuri-policy-collect --out DIR [--dry]\n"
    "  --controller DIR --profile DIR --serial DEVICE --gamepad "
    "/dev/input/eventN\n"
    "  --speed-mm-s 40 --radius-mm 50 --line-mm 150 --laps 3 --pitch-rate-rad-s 0.2 --enable-slew\n"
    "  --max-error-mm 30 --max-angle-deg 15 --suffix LABEL --record-seconds 600 --record-on-start\n"
    "  --scripted --duration-s S --queue-records 4096 --read-chunk-bytes 512\n"
    "  --check   verify the controller and time it; opens no devices\n"
    "Trained valve controller with the dataset recorder. PWM is LIVE by default; --dry suppresses "
    "I2C.\n"
    "A=record/save X=pump Start=controller on/off B=controller/PID D-pad up/down=motion "
    "left/right=speed.\n"
    "Motions: sticks (left stick moves the edge, triggers turn the bucket,\n"
    "  right stick slews with --enable-slew), circle, line.\n"
    "With the controller off the sticks drive the valves, as in kaivuri-mlp-collect.\n"
    "Scripted input: start, save, pump, control, pid, motion NAME, speed MM_S, sticks X Z PITCH,\n"
    "  manual SLEW BOOM ARM BUCKET, quit.\n";

// The first entry of a /dev/.../by-id directory whose name contains `part`.
std::string find_device(const fs::path &directory, const std::string &part,
                        const std::string &fallback) {
    std::error_code error;
    std::string found;
    for (const auto &entry : fs::directory_iterator(directory, error)) {
        const auto name = entry.path().filename().string();
        if (name.find(part) != std::string::npos &&
            (found.empty() || entry.path().string() < found))
            found = entry.path().string();
    }
    return found.empty() ? fallback : found;
}
} // namespace
AppOptions parse_options(int argc, char **argv) {
    AppOptions o;
    const fs::path source = NATIVE_SOURCE;
    o.profile = source.parent_path() / "configuration_files/profiles/jetson";
    o.controller = source / "controller";
    auto &m = o.motion;
    int laps = 3;
    Args args(argc, argv);
    while (args.next()) {
        if (args.is("--out"))
            o.out = args.value();
        else if (args.is("--controller"))
            o.controller = args.value();
        else if (args.is("--profile"))
            o.profile = args.value();
        else if (args.is("--serial"))
            o.serial = args.value();
        else if (args.is("--gamepad"))
            o.gamepad = args.value();
        else if (args.is("--suffix"))
            o.suffix = args.value();
        else if (args.is("--speed-mm-s"))
            m.speed = args.finite() / 1000;
        else if (args.is("--radius-mm"))
            m.radius = args.finite() / 1000;
        else if (args.is("--line-mm"))
            m.length = args.finite() / 1000;
        else if (args.is("--laps"))
            laps = args.integer();
        else if (args.is("--pitch-rate-rad-s"))
            o.pitch_rate = args.finite();
        else if (args.is("--max-error-mm"))
            o.max_error = args.finite() / 1000;
        else if (args.is("--max-angle-deg"))
            o.max_angle = args.finite() * pi / 180;
        else if (args.is("--enable-slew"))
            o.slew = true;
        else if (args.is("--dry"))
            o.dry = true;
        else if (args.is("--check"))
            o.check = true;
        else if (args.is("--scripted"))
            o.scripted = true;
        else if (args.is("--record-on-start"))
            o.record_on_start = true;
        else if (args.is("--duration-s"))
            o.duration = args.finite();
        else if (args.is("--record-seconds"))
            o.record_seconds = args.finite();
        else if (args.is("--queue-records"))
            o.queue = args.natural();
        else if (args.is("--read-chunk-bytes"))
            o.read_chunk = args.natural();
        else if (args.is("--help")) {
            std::cout << usage;
            std::exit(0);
        } else
            args.unknown();
    }
    if (o.serial.empty())
        o.serial = find_device("/dev/serial/by-id", "IMU_Reader", "/dev/ttyACM0");
    if (o.gamepad.empty() && !o.scripted && !o.check) {
        o.gamepad = find_device("/dev/input/by-id", "-event-joystick", "");
        require(!o.gamepad.empty(), "no gamepad found; connect one or pass --gamepad");
    }
    require(o.check || !o.out.empty(), "missing --out DIR");
    require(m.speed >= .01 && m.speed <= .06 && m.radius >= .02 && m.radius <= .15 &&
                m.length >= .04 && m.length <= .4 && laps >= 1 && laps <= 50 && o.pitch_rate > 0 &&
                o.pitch_rate <= .3 && o.max_error > 0 && o.max_error <= .05 && o.max_angle > 0 &&
                o.max_angle <= pi / 9,
            "bounds: speed 10..60 mm/s, radius 20..150 mm, line 40..400 mm, 1..50 laps, pitch rate "
            "<= 0.3 rad/s, "
            "error <= 50 mm and 20 deg");
    require(!(o.duration < 0 || o.duration > 86400 || o.record_seconds <= 0 ||
              o.record_seconds > 86400 || o.queue < 16 || o.queue > 65536 ||
              (o.queue & (o.queue - 1)) || o.read_chunk == 0 || o.read_chunk > 8192),
            "invalid duration or queue options");
    m.laps = unsigned(laps);
    require(o.suffix.size() <= 100, "suffix too long");
    for (char &c : o.suffix)
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '-')
            c = '_';
    return o;
}
Runtime load_runtime(const AppOptions &o, const policy::Controller &controller) {
    Runtime r;
    r.robot = collection::load_robot(o.profile);
    require(r.robot.hardware.frequency == 100, "the controller requires 100 Hz PWM");
    auto &m = r.metadata;
    m.config = r.robot.hardware;
    m.config.control_hz = 100;
    m.dry = o.dry;
    m.slew = o.slew;
    m.suffix = o.suffix;
    m.collector = "kaivuri-policy-collect";
    m.source_revision = NATIVE_GIT_REVISION;
    m.executable_sha256 = sha256_file("/proc/self/exe");
    m.collection_id = std::to_string(std::chrono::duration_cast<std::chrono::microseconds>(
                                         std::chrono::system_clock::now().time_since_epoch())
                                         .count()) +
                      "-policy-" + std::to_string(getpid());
    std::ostringstream options;
    options << std::setprecision(17) << std::boolalpha
            << "{\"profile\":" << json_quote(fs::absolute(o.profile).string())
            << ",\"controller\":" << json_quote(fs::absolute(o.controller).string())
            << ",\"serial\":" << json_quote(o.serial.string())
            << ",\"gamepad\":" << json_quote(o.gamepad) << ",\"scripted\":" << o.scripted
            << ",\"speed_m_s\":" << o.motion.speed << ",\"radius_m\":" << o.motion.radius
            << ",\"line_m\":" << o.motion.length << ",\"laps\":" << o.motion.laps
            << ",\"pitch_rate_rad_s\":" << o.pitch_rate << ",\"max_error_m\":" << o.max_error
            << ",\"max_angle_rad\":" << o.max_angle << '}';
    m.options_json = options.str();
    for (const auto &name : collection::profile_files(o.profile))
        m.files.emplace_back("profile/" + name, read_file(o.profile / name));
    m.files.emplace_back("controller.json", controller.description);
    return r;
}
} // namespace kaivuri::policycollect
