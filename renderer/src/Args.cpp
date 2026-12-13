#include "Args.h"

#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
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
    "  --font-mono 路径    HUD 的等宽字体文件。默认按平台找系统字体，找不到用内置字体\n"
    "  --font-cjk 路径      HUD 的中文字体文件，和等宽的合并。默认按平台找系统字体，找不到时 HUD 用英文\n"
    "  --headless           不开窗口，离屏按 60 Hz 跑\n"
    "  --screenshot 路径    离屏跑完把最后一帧存成 PNG（隐含 --headless，默认跑 2 秒；--autoplay 时等输赢定了再退）\n"
    "  --dump-beats 起:止:目录\n"
    "                      逐拍留图：离屏时把第“起”到第“止”拍上屏的画面逐拍存成 PNG，目录里另有 beats.csv\n"
    "                      （拍号、这一拍的时刻、画面上的神经帧；时刻和 client_frames.csv 的 t_submit_ns 相同）。\n"
    "                      拍号从上屏第一个神经帧的那一拍数起。隐含 --headless；目录里已经有留图就报错。\n"
    "                      配 --no-hud，存下的才是画面本身。留图的拍不量 GPU 的时间；不带 --duration-s 时留到\n"
    "                      第“止”拍就退\n"
    "  --duration-s 秒      播放这么久以后自动退出，可以带小数，默认 0（不自动退出）\n"
    "  --until-frame N      上屏到第 N 个神经帧（从 0 数）就退出，默认不设。按时钟退出的 --duration-s 停在哪一帧\n"
    "                      上随机器状态变：主循环起点到第一个帧上屏的间隔不是常数。要截指定的一帧就用它\n"
    "  --source mock|engine 指标里记的帧来源，默认 mock\n"
    "  --session 名字       指标里的会话名，默认 A4\n"
    "  --metrics-dir 目录   把三份 CSV 写到这里，默认不写\n"
    "  --poses              发客户端相机算出的位姿（连上后先发一次重开）；默认不发，位姿由云端算\n"
    "  --script-keys        没有窗口时照 lingbot play 的脚本点按 W：从第一个神经帧起，每 2.5 秒按 0.4 秒\n"
    "  --no-warp            不做重投影；开着 --poses 时默认做\n"
    "  --no-pose-lerp       不按视频帧插值位姿：一个隐帧的 4 帧都当成在隐帧自己的位姿上（C15 以前的做法，\n"
    "                      对照用）；默认把第 j 张记在从上一个隐帧走到这一个的 (j+1)/4 处\n"
    "  --warp-max-deg 度    重投影一拍最多转这么多度，要转的更多时只转这么多，默认 10。转出画面的那一条默认做梦雾\n"
    "                      柔化淡出，压低上限或切 --warp-edge clamp 可对比（data/metrics/2026-12-14_C16_warp_clamp/）；\n"
    "                      有窗口时按 [ 和 ] 现场减、加 1 度\n"
    "  --warp-edge fade|clamp\n"
    "                      画外边缘处理：fade 柔和雾化淡出（默认），clamp 原样硬拉伸（对照与 C16 回归）\n"
    "  --no-telescope       关掉按住右键的 2× 望远镜（C14）\n"
    "  --script-zoom 倍率   离屏测试望远镜缩放倍率（1.0 到 4.0），默认 1.0\n"
    "  --script-look 度[,度]\n"
    "                      没有窗口时把相机转到这个朝向（偏航[,俯仰]，度）：第一个神经帧之后 0.1 秒开始，\n"
    "                      每拍 0.75 度（方向键在 60 Hz 下一拍的量），到了就不再动\n"
    "  --script-look-delay 秒\n"
    "                      --script-look 从第一个神经帧上屏多少秒以后开始转，默认 0.1。刚连上时流的第一个\n"
    "                      chunk 没有位姿回显（它在客户端发出第一条 CONTROL 之前就开始生成了），要在那之后\n"
    "                      的 chunk 里转，就把它调大\n"
    "  --script-reset 秒   没有窗口时，第一个神经帧上屏这么多秒以后重开一次，和按 R 走同一条路。默认不设\n"
    "  --intrinsics fx,fy,cx,cy\n"
    "                      针孔相机的内参，按 832x464 的像素给；默认是引擎 lake 场景（examples/03）的\n"
    "  --beacon x,y,z       在客户端坐标里放一个信标，画成前景的柱子（u，x 右、y 下、z 前，开局站的地方是\n"
    "                      原点）。可以给多次。开着 --game 时不理\n"
    "  --game               玩“梦里的测绘”：三个信标按种子放，靠信号计找、走近了按 F 定位，三个都定位以后\n"
    "                      回到开局的地方提交，限时 150 秒。相机由客户端算，隐含 --poses。一轮生成是一局：\n"
    "                      按 R 或引擎自己重开一轮，都换新的一局\n"
    "  --seed N             布局的种子：给了每一局都是它（按 R 是同一个布局），不给每局随机。HUD 和退出时的\n"
    "                      汇总里都印着种子\n"
    "  --ground u           信标的底面在相机下方多远，默认 3（占位）\n"
    "  --ground-walk        开启 C13 贴地走（平移锁在水平面、禁 Q/E；--game 下默认开）\n"
    "  --free-fly           关闭贴地走，恢复沿 3D 视线移动与 Q/E 升降（调试/回退用）\n"
    "  --no-post            关掉 C2 自定义 GLSL 后处理着色器（定位扫描波、低时间暗角、望远镜目镜）\n"
    "  --time-limit 秒      覆盖限时；默认用规则里的 150 秒。脚本的超时用它调短\n"
    "  --autoplay           脚本自己玩：照着信标的真值走过去、按 F、回落点，赢了或输了 2 秒以后退出。\n"
    "                      只给脚本的通关和超时用\n"
    "  --instruments-only  只画游戏的仪器面板，不画调试面板和底部的输入叠层；按 H 调回来\n"
    "  --help               这段说明\n"
    "\n"
    "按键：WASD、QE、方向键、Shift 和鼠标发给云端；H 开关 HUD，空格暂停，R 重开，Esc 退出；\n"
    "      开着 --game 时 F 定位。\n";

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

// 数的小数点后面最多留 6 位，去掉末尾的 0：报错时写范围用。
std::string shown(double value) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", value);
    return buf;
}

// 小数。范围两头都含；NaN 和无穷不要。
double real(std::string_view text, std::string_view option, double low, double high) {
    const std::string s(text);
    char* end = nullptr;
    const double value = std::strtod(s.c_str(), &end);
    if (s.empty() || std::isspace(static_cast<unsigned char>(s.front())) != 0 ||
        end != s.c_str() + s.size() || !std::isfinite(value)) {
        bad(option, "要一个数，得到「" + s + "」");
    }
    if (value < low || value > high) {
        bad(option, "要在 " + shown(low) + " 到 " + shown(high) + " 之间");
    }
    return value;
}

// "fx,fy,cx,cy"，四个数。
std::array<double, 4> quadruple(std::string_view text, std::string_view option) {
    std::array<double, 4> out{};
    size_t begin = 0;
    for (size_t i = 0; i < 4; ++i) {
        const size_t comma = text.find(',', begin);
        if ((i < 3) != (comma != std::string_view::npos)) {
            bad(option, "要写成四个数，用逗号隔开，例如 415.53,401.84,415.78,231.79");
        }
        const std::string_view part = text.substr(begin, comma == std::string_view::npos
            ? std::string_view::npos : comma - begin);
        out[i] = real(part, option, -100000.0, 100000.0);
        begin = comma == std::string_view::npos ? text.size() : comma + 1;
    }
    return out;
}

} // namespace

Args parseArgs(int argc, char** argv) {
    bool groundWalkOverride = false;
    bool freeFlyOverride = false;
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
        } else if (const auto v = valueOf(arg, "font-mono", i, argc, argv)) {
            args.fontMonoPath = std::string(*v);
        } else if (const auto v = valueOf(arg, "font-cjk", i, argc, argv)) {
            args.fontCjkPath = std::string(*v);
        } else if (arg == "--headless") {
            args.headless = true;
        } else if (const auto v = valueOf(arg, "screenshot", i, argc, argv)) {
            args.screenshotPath = std::string(*v);
        } else if (const auto v = valueOf(arg, "dump-beats", i, argc, argv)) {
            const size_t firstColon = v->find(':');
            const size_t secondColon = firstColon == std::string_view::npos ? std::string_view::npos
                : v->find(':', firstColon + 1);
            if (firstColon == std::string_view::npos || secondColon == std::string_view::npos) {
                bad("dump-beats", "要写成 起:止:目录，例如 200:420:/tmp/g3_turn_a");
            }
            BeatDumpSpec spec;
            spec.first = number<int64_t>(v->substr(0, firstColon), "dump-beats", int64_t{0}, int64_t{100000000});
            spec.last = number<int64_t>(v->substr(firstColon + 1, secondColon - firstColon - 1), "dump-beats",
                                        int64_t{0}, int64_t{100000000});
            spec.dir = std::string(v->substr(secondColon + 1));
            if (spec.last < spec.first) {
                bad("dump-beats", "“止”不能小于“起”");
            }
            if (spec.last - spec.first > 1000000) {
                bad("dump-beats", "一次最多留一百万拍");
            }
            if (spec.dir.empty()) {
                bad("dump-beats", "目录不能是空的");
            }
            args.dumpBeats = spec;
            args.headless = true;
            args.headless = true;
        } else if (const auto v = valueOf(arg, "duration-s", i, argc, argv)) {
            args.durationSeconds = real(*v, "duration-s", 0.0, 86400.0);
        } else if (const auto v = valueOf(arg, "until-frame", i, argc, argv)) {
            args.untilFrame = number<uint64_t>(*v, "until-frame", 1, 1000000000);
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
        } else if (arg == "--no-warp") {
            args.noWarp = true;
        } else if (arg == "--no-pose-lerp") {
            args.noPoseLerp = true;
        } else if (const auto v = valueOf(arg, "warp-max-deg", i, argc, argv)) {
            args.warpMaxDeg = real(*v, "warp-max-deg", 0.1, 90.0);
        } else if (const auto v = valueOf(arg, "warp-edge", i, argc, argv)) {
            if (*v != "fade" && *v != "clamp") {
                bad("warp-edge", "只能是 fade 或 clamp");
            }
            args.warpEdgeFade = (*v == "fade");
        } else if (arg == "--no-telescope") {
            args.noTelescope = true;
        } else if (const auto v = valueOf(arg, "script-zoom", i, argc, argv)) {
            args.scriptZoom = real(*v, "script-zoom", 1.0, 4.0);
        } else if (const auto v = valueOf(arg, "script-look", i, argc, argv)) {
            const size_t comma = v->find(',');
            args.scriptYawDeg = real(v->substr(0, comma), "script-look", -180.0, 180.0);
            args.scriptPitchDeg = comma == std::string_view::npos
                ? 0.0 : real(v->substr(comma + 1), "script-look", -45.0, 45.0);
            args.scriptLook = true;
        } else if (const auto v = valueOf(arg, "script-look-delay", i, argc, argv)) {
            args.scriptLookDelaySeconds = real(*v, "script-look-delay", 0.0, 3600.0);
        } else if (const auto v = valueOf(arg, "script-reset", i, argc, argv)) {
            args.scriptResetSeconds = real(*v, "script-reset", 0.0, 3600.0);
        } else if (const auto v = valueOf(arg, "intrinsics", i, argc, argv)) {
            const std::array<double, 4> k = quadruple(*v, "intrinsics");
            if (k[0] <= 0.0 || k[1] <= 0.0 || k[2] <= 0.0 || k[2] >= 832.0 || k[3] <= 0.0 || k[3] >= 464.0) {
                bad("intrinsics", "fx、fy 要大于 0，cx 要在 0 和 832 之间，cy 要在 0 和 464 之间");
            }
            args.fx = k[0];
            args.fy = k[1];
            args.cx = k[2];
            args.cy = k[3];
            args.hasIntrinsics = true;
        } else if (const auto v = valueOf(arg, "beacon", i, argc, argv)) {
            std::array<double, 3> xyz{};
            size_t begin = 0;
            for (size_t part = 0; part < 3; ++part) {
                const size_t comma = v->find(',', begin);
                if ((part < 2) != (comma != std::string_view::npos)) {
                    bad("beacon", "要写成三个数，用逗号隔开，例如 -8,0,25");
                }
                xyz[part] = real(v->substr(begin, comma == std::string_view::npos
                    ? std::string_view::npos : comma - begin), "beacon", -100000.0, 100000.0);
                begin = comma == std::string_view::npos ? v->size() : comma + 1;
            }
            args.beacons.push_back(xyz);
        } else if (arg == "--game") {
            args.game = true;
        } else if (arg == "--ground-walk") {
            groundWalkOverride = true;
            freeFlyOverride = false;
        } else if (arg == "--free-fly") {
            freeFlyOverride = true;
            groundWalkOverride = false;
        } else if (arg == "--no-post") {
            args.noPost = true;
        } else if (const auto v = valueOf(arg, "seed", i, argc, argv)) {
            args.seed = number<uint64_t>(*v, "seed", 0, UINT64_MAX);
        } else if (const auto v = valueOf(arg, "ground", i, argc, argv)) {
            args.groundHeight = real(*v, "ground", -1000.0, 1000.0);
        } else if (const auto v = valueOf(arg, "time-limit", i, argc, argv)) {
            args.timeLimitSeconds = real(*v, "time-limit", 0.0, 100000.0);
        } else if (arg == "--autoplay") {
            args.autoplay = true;
        } else if (arg == "--instruments-only") {
            args.instrumentsOnly = true;
        } else {
            throw std::runtime_error("不认识的参数「" + std::string(arg) + "」\n\n" + kUsage);
        }
    }
    // 游戏里位置和朝向是判定的依据，相机由客户端算：--game 隐含 --poses 与默认贴地走（C13）
    if (args.game) {
        args.poses = true;
    }
    args.groundWalk = groundWalkOverride || (args.game && !freeFlyOverride);
    return args;
}
