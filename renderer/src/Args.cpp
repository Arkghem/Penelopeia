#include "Args.h"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

const char* kUsage =
    "用法：penelopeia_renderer [选项]\n"
    "  --host 地址          云端桥接或假桥接的地址，默认 127.0.0.1\n"
    "  --port 端口          默认 9000\n"
    "  --window 宽x高       窗口大小，单位是点，默认 832x464\n"
    "  --buffer-ms 毫秒     抖动缓冲的目标深度，默认 500\n"
    "  --validate           开 Vulkan 验证层\n"
    "  --no-hud             不画 HUD\n"
    "  --headless           不开窗口，离屏按 60 Hz 跑\n"
    "  --screenshot 路径    离屏跑完把最后一帧存成 PNG（隐含 --headless，默认跑 2 秒）\n"
    "  --duration-s 秒      播放这么久以后自动退出，默认 0（不自动退出）\n"
    "  --source mock|engine 指标里记的帧来源，默认 mock\n"
    "  --session 名字       指标里的会话名，默认 A4\n"
    "  --metrics-dir 目录   把三份 CSV 写到这里，默认不写\n"
    "  --poses              发客户端相机算出的位姿（连上后先发一次重开）；默认不发，位姿由云端算\n"
    "  --script-keys        没有窗口时照 lingbot play 的脚本点按 W：从第一个神经帧起，每 2.5 秒按 0.4 秒\n"
    "  --help               这段说明\n"
    "\n"
    "按键：WASD、QE、方向键、Shift 和鼠标发给云端；H 开关 HUD，空格暂停，R 重开，Esc 退出。\n";

[[noreturn]] void bad(std::string_view option, const std::string& why) {
    throw std::runtime_error("--" + std::string(option) + "：" + why);
}

// "--name=value" 和 "--name value" 都认。
std::optional<std::string_view> valueOf(std::string_view arg, std::string_view name, int& i, int argc,
                                        char** argv) {
    if (arg == "--" + std::string(name)) {
        if (i + 1 >= argc) {
            bad(name, "后面缺一个值");
        }
        return std::string_view(argv[++i]);
    }
    const std::string prefix = "--" + std::string(name) + "=";
    if (arg.substr(0, prefix.size()) == prefix) {
        return arg.substr(prefix.size());
    }
    return std::nullopt;
}

template <typename T>
T number(std::string_view text, std::string_view option, T low, T high) {
    T value{};
    const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc() || ptr != text.data() + text.size()) {
        bad(option, "要一个整数，得到「" + std::string(text) + "」");
    }
    if (value < low || value > high) {
        bad(option, "要在 " + std::to_string(low) + " 到 " + std::to_string(high) + " 之间");
    }
    return value;
}

} // namespace

Args parseArgs(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            fputs(kUsage, stdout);
            std::exit(0);
        }
        if (const auto v = valueOf(arg, "host", i, argc, argv)) {
            args.host = std::string(*v);
        } else if (const auto v = valueOf(arg, "port", i, argc, argv)) {
            args.port = number<uint16_t>(*v, "port", 1, 65535);
        } else if (const auto v = valueOf(arg, "window", i, argc, argv)) {
            const auto x = v->find('x');
            if (x == std::string_view::npos) {
                bad("window", "要写成 宽x高，例如 832x464");
            }
            args.windowWidth = number<uint32_t>(v->substr(0, x), "window", 64, 7680);
            args.windowHeight = number<uint32_t>(v->substr(x + 1), "window", 64, 4320);
        } else if (const auto v = valueOf(arg, "buffer-ms", i, argc, argv)) {
            args.bufferMs = number<uint32_t>(*v, "buffer-ms", 0, 10000);
        } else if (arg == "--validate") {
            args.validate = true;
        } else if (arg == "--no-hud") {
            args.noHud = true;
        } else if (arg == "--headless") {
            args.headless = true;
        } else if (const auto v = valueOf(arg, "screenshot", i, argc, argv)) {
            args.screenshotPath = std::string(*v);
            args.headless = true;
        } else if (const auto v = valueOf(arg, "duration-s", i, argc, argv)) {
            args.durationSeconds = number<uint32_t>(*v, "duration-s", 0, 86400);
        } else if (const auto v = valueOf(arg, "source", i, argc, argv)) {
            if (*v != "mock" && *v != "engine") {
                bad("source", "只能是 mock 或 engine");
            }
            args.source = std::string(*v);
        } else if (const auto v = valueOf(arg, "session", i, argc, argv)) {
            args.sessionName = std::string(*v);
        } else if (const auto v = valueOf(arg, "metrics-dir", i, argc, argv)) {
            args.metricsDir = std::string(*v);
        } else if (arg == "--poses") {
            args.poses = true;
        } else if (arg == "--script-keys") {
            args.scriptKeys = true;
        } else {
            throw std::runtime_error("不认识的参数「" + std::string(arg) + "」\n\n" + kUsage);
        }
    }
    return args;
}
