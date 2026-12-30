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
    "  --screenshot 路径    离屏跑完把最后一帧存成 PNG（隐含 --headless，默认跑 2 秒）\n"
    "  --dump-beats 起:止:目录\n"
    "                      逐拍留图：离屏时把第“起”到第“止”拍上屏的画面逐拍存成 PNG，目录里另有 beats.csv\n"
    "                      （拍号、这一拍的时刻、画面上的神经帧；时刻和 client_frames.csv 的 t_submit_ns 相同）。\n"
    "                      拍号从上屏第一个神经帧的那一拍数起。隐含 --headless；目录里已经有留图就报错。\n"
    "                      配 --no-hud，存下的才是画面本身。留图的拍不量 GPU 的时间；不带 --duration-s 时留到\n"
    "  --dump-ab-no-motion-blur  留图的每一拍再画一遍不做动态模糊的，存成 beat_NNNNNN_off.png（同一拍、同一张神经帧、\n"
    "                      同一个物理状态，只差这一个开关；两次运行之间每拍放哪张神经帧会差，跨运行比不出这个差）。要配 --dump-beats\n"
    "  --dump-ab-no-dissolve  同上，第二遍不做溶解噪声（--dissolve 大于 0 时才有这一遍）。两个都给时第二遍两样都不做\n"
    "  --dump-ab-no-drone  再画一遍不画无人机的，存成 beat_NNNNNN_bg.png（同一拍的背景，量无人机占了多少像素用）。要配 --dump-beats 和 --drone\n"
    "                      第“止”拍就退\n"
    "  --duration-s 秒      播放这么久以后自动退出，可以带小数，默认 0（不自动退出）\n"
    "  --until-frame N      上屏到第 N 个神经帧（从 0 数）就退出，默认不设。按时钟退出的 --duration-s 停在哪一帧\n"
    "                      上随机器状态变：主循环起点到第一个帧上屏的间隔不是常数。要截指定的一帧就用它\n"
    "  --source mock|engine 指标里记的帧来源，默认 mock\n"
    "  --session 名字       指标里的会话名，默认 A4\n"
    "  --metrics-dir 目录   把三份 CSV 写到这里，默认不写\n"
    "  --poses              发客户端相机算出的位姿（连上后先发一次重开）；默认不发，位姿由云端算\n"
    "  --script-keys        没有窗口时照 lingbot play 的脚本点按 W：从第一个神经帧起，每 2.5 秒按 0.4 秒\n"
    "  --start-frames n     起步攒够 max(缓冲目标, n) 帧再放，从最旧的一帧放起（B3b：每轮的首块比正常节奏晚\n"
    "                      0.37 到 0.8 秒，攒到缓冲目标就在那里欠载）；默认 17，一轮的首块 13 帧加下一块的头一组\n"
    "                      4 帧。给 0 是 12 月 16 日以前的规则（只看缓冲目标），对照用\n"
    "  --no-stale-drop      重开以后上一轮的剩帧照旧接进缓冲（对照）；默认丢掉：带 FIRST 的 ACK 到了，chunk 号\n"
    "                      比它小的帧不再解码、缓冲里已经有的清掉，会话的 stale_frames_dropped 记总数\n"
    "  --no-warp            不做重投影；开着 --poses 时默认做\n"
    "  --no-pose-lerp       不按视频帧插值位姿：一个隐帧的 4 帧都当成在隐帧自己的位姿上（C15 以前的做法，\n"
    "                      对照用）；默认把第 j 张记在从上一个隐帧走到这一个的 (j+1)/4 处\n"
    "  --warp-max-deg 度    重投影一拍最多转这么多度，要转的更多时只转这么多，默认 10。转出画面的那一条默认做边缘\n"
    "                      雾化淡出，压低上限或切 --warp-edge clamp 可对比（data/metrics/2026-12-14_C16_warp_clamp/）；\n"
    "                      有窗口时按 [ 和 ] 现场减、加 1 度\n"
    "  --warp-edge fade|clamp\n"
    "                      画外边缘处理：fade 雾化淡出（默认），clamp 原样硬拉伸（对照与 C16 回归）\n"
    "  --script-look 度[,度]\n"
    "                      没有窗口时把相机转到这个朝向（偏航[,俯仰]，度）：第一个神经帧之后 0.1 秒开始，\n"
    "                      每拍 0.75 度（方向键在 60 Hz 下一拍的量），到了就不再动\n"
    "  --script-look-delay 秒\n"
    "                      --script-look 从第一个神经帧上屏多少秒以后开始转，默认 0.1。刚连上时流的第一个\n"
    "                      chunk 没有位姿回显（它在客户端发出第一条 CONTROL 之前就开始生成了），要在那之后\n"
    "                      的 chunk 里转，就把它调大\n"
    "  --script-reset 秒   没有窗口时，第一个神经帧上屏这么多秒以后重开一次，和按 R 走同一条路。默认不设\n"
    "  --script-look-every 秒\n"
    "                      --script-look 到了以后隔这么多秒落点再挪同样多、再转一次，一直到运行结束（量按键到\n"
    "                      重投影帧的延迟用，B5）。按“还差多少”走，偏航可以一直累加；只给偏航用，俯仰累加会\n"
    "                      顶到相机的上限。默认 0，只转一次\n"
    "  --script-pause 起:止[,起:止]\n"
    "                      没有窗口时，第一个神经帧上屏以后，在这几段时间里替玩家按着空格（秒），和按空格\n"
    "                      走同一条路：桥接让引擎停下，节拍器停表，解除后从停下的那一帧接着放（B1）。默认不设\n"
    "  --intrinsics fx,fy,cx,cy\n"
    "                      针孔相机的内参，按 832x464 的像素给；默认是引擎 lake 场景（examples/03）的\n"
    "  --fly                飞行：机体驱动、追尾相机，位姿由追尾相机算（隐含 --poses）。鼠标是横滚和俯仰的摇杆\n"
    "                      （自己回中），W、S 加减油门，A、D 偏航，M 切换角度和手动模式，R 重新起飞。\n"
    "                      不开它就是步行的相机\n"
    "  --flight-mode angle|manual\n"
    "                      角度模式（默认）：松杆自平，倾角最多 35 度，偏航率最多 45 度/秒；手动模式：杆量就是\n"
    "                      机体的角速度，不自平\n"
    "  --meters-per-u 数    场景的尺度，极速和相机速度的换算用，默认 0.9（长城量到 0.90 到 0.92，巨石阵 0.58）\n"
    "  --no-wind            没有风（默认有：定常 0.6 米/秒加阵风 0.3）\n"
    "  --script-flight      没有窗口时照脚本飞（起飞、加速、巡航、转半圈、飞回来、逆风、落地，44 秒），要配 --fly\n"
    "  --flight-fixed-step  离屏的脚本飞行按拍走：每拍正好 1/60 秒，脚本的时刻和物理都按它算，两次运行在同一拍上的状态\n"
    "                      逐位相同（带不带一个效果的两张截图、两段留图能逐像素比）。要配 --script-flight\n"
    "  --drone [路径.glb]   无人机的模型（glTF 2.0 的 .glb，贴图嵌在里面或者和它放在一个目录），要配 --fly。\n"
    "                      按背景此刻对应的相机和同一份内参投影，Cook-Torrance 着色；不给 --drone 就不画。\n"
    "                      路径不给是默认的模型 assets/drone/inspire2.glb（DJI Inspire 2，不进仓库，\n"
    "                      取法见 assets/drone/来源说明.md）\n"
    "  --drone-size 数      模型在水平方向最长的一边画成多少米；默认的模型是 0.70（真实大小），给了路径的模型是 0.30；\n"
    "                      0 用模型原来的尺寸和位置\n"
    "  --drone-yaw 度       先绕模型的竖直轴转多少度（机头不朝模型 +z 的），默认 0\n"
    "  --drone-up y|z       模型的竖直轴：y（glTF 的规定，默认）或 z（按 Blender 的坐标导出、没换的）\n"
    "  --no-props           桨不画也不转。默认：模型自己带桨、认得出枢轴时转它自己的，认不出时按飞行的参数画四个；\n"
    "                      转快了盖一片半透明的桨盘\n"
    "  --no-model-props     不转模型自己的桨，按飞行的参数画四个桨叶（对照）\n"
    "  --no-image-light    无人机的灯光用固定的占位光（对照）。默认从上屏的神经帧里解算：环境光是一阶球谐，太阳是亮斑的质心\n"
    "  --no-specular-env   不用镜面环境光（C22，对照）：开着无人机和画面解算时，神经帧画进一张持久立方图，金属按\n"
    "                      反射方向取它（粗糙度选 mip）。关掉就只有太阳的高光和漫反射的环境光\n"
    "  --sun x,y,z,强度    方向光的方向手动给：基准里指向太阳的方向（x 右、y 下、z 前），不给就是默认的；强度可以不给\n"
    "                      （从画面来），给 0 是关掉方向光。环境光总是从画面解算。例：--sun -0.5,-0.55,-0.67,2.4\n"
    "  --light-tau 秒      光照在时间上平滑的时间常数，默认 0.5\n"
    "  --ambient-scale 倍  解算的环境光的倍率，默认 3.0（本人 12 月 30 日现场定的）；窗口里按 Z 减、X 加（一步 0.05，0 到 3）\n"
    "  --sun-scale 倍      解算的方向光的倍率，默认 1.5；窗口里按 C 减、V 加\n"
    "  --metallic-boost x  金属度的加成，默认 0.3（本人 12 月 30 日现场定的；Inspire 2 的贴图几乎全非金属）；窗口里按 B 减、N 加（−1 到 1）\n"
    "  --roughness-scale x 粗糙度的缩放，默认 0.3，小于 1 更亮更金属；窗口里按 F 减、G 加（0.05 到 4）\n"
    "  --post              后处理（C20）：场景图上做泛光和色调映射。开着无人机时默认就开；不画无人机时要它就写这个\n"
    "  --no-post           关掉后处理，走 C18 的路\n"
    "  --bloom-threshold x 泛光的软阈值的起点（线性的亮度），默认 0.8；--bloom-knee x 膝的宽，默认 0.4；\n"
    "                      --bloom-strength x 加到场景上的比例，默认 0.15\n"
    "  --no-tonemap        后处理只留泛光，不做色调映射（默认做 PBR Neutral 的高光压缩：最大的通道到 0.76 以上的像素压暗一点，白从 255 到 241）\n"
    "  --shutter-deg x     动态模糊的快门角度：180 是两拍之间的一半，0 是关；默认 180\n"
    "  --motion-samples n  沿拖影取几个点，默认 8；--motion-max-px x 位移的上限（像素），默认 40\n"
    "  --no-motion-blur    关掉动态模糊（对照）\n"
    "  --dissolve x        溶解噪声（C21）的强度，0 到 1，默认 0.5；0 是关。开着 --drone 时默认开：轮廓和桨叶按像素和上屏的\n"
    "                      神经帧碎成颗粒，机体内部实心，表面带一层颗粒，图案每个神经帧换一次\n"
    "  --dissolve-grain x  颗粒的幅度，默认 0.12；--dissolve-cell x 噪声的格子（目标图的像素），默认 5\n"
    "  --help               这段说明\n"
    "\n"
    "按键：WASD、QE、方向键、Shift 和鼠标发给云端；H 开关 HUD，空格暂停，R 重开，Esc 退出。\n"
    "开着 --fly 时键鼠是飞机的摇杆，位姿发给云端；M 切换模式。\n";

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
        } else if (const auto v = valueOf(arg, "start-frames", i, argc, argv)) {
            args.startFrames = static_cast<int>(number<long long>(*v, "start-frames", 0, 256));
        } else if (arg == "--no-stale-drop") {
            args.noStaleDrop = true;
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
        } else if (const auto v = valueOf(arg, "script-look", i, argc, argv)) {
            const size_t comma = v->find(',');
            args.scriptYawDeg = real(v->substr(0, comma), "script-look", -180.0, 180.0);
            args.scriptPitchDeg = comma == std::string_view::npos
                ? 0.0 : real(v->substr(comma + 1), "script-look", -45.0, 45.0);
            args.scriptLook = true;
        } else if (const auto v = valueOf(arg, "script-look-delay", i, argc, argv)) {
            args.scriptLookDelaySeconds = real(*v, "script-look-delay", 0.0, 3600.0);
        } else if (const auto v = valueOf(arg, "script-look-every", i, argc, argv)) {
            args.scriptLookEverySeconds = real(*v, "script-look-every", 0.0, 3600.0);
        } else if (const auto v = valueOf(arg, "script-reset", i, argc, argv)) {
            args.scriptResetSeconds = real(*v, "script-reset", 0.0, 3600.0);
        } else if (const auto v = valueOf(arg, "script-pause", i, argc, argv)) {
            size_t begin = 0;
            for (;;) {
                const size_t comma = v->find(',', begin);
                const std::string_view item = v->substr(begin, comma == std::string_view::npos ? std::string_view::npos : comma - begin);
                const size_t colon = item.find(':');
                if (colon == std::string_view::npos) {
                    bad("script-pause", "每一段写成 起:止，秒，用冒号隔开");
                }
                const double from = real(item.substr(0, colon), "script-pause", 0.0, 3600.0);
                const double to = real(item.substr(colon + 1), "script-pause", 0.0, 3600.0);
                if (!(from < to)) {
                    bad("script-pause", "每一段的止要比起大");
                }
                args.scriptPause.emplace_back(from, to);
                if (comma == std::string_view::npos) {
                    break;
                }
                begin = comma + 1;
            }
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
        } else if (arg == "--fly") {
            args.fly = true;
        } else if (const auto v = valueOf(arg, "flight-mode", i, argc, argv)) {
            if (*v != "angle" && *v != "manual") {
                bad("flight-mode", "只能是 angle 或 manual");
            }
            args.manualMode = (*v == "manual");
        } else if (const auto v = valueOf(arg, "meters-per-u", i, argc, argv)) {
            args.metersPerU = real(*v, "meters-per-u", 0.05, 100.0);
        } else if (arg == "--no-wind") {
            args.noWind = true;
        } else if (arg == "--script-flight") {
            args.scriptFlight = true;
        } else if (arg == "--flight-fixed-step") {
            args.flightFixedStep = true;
        } else if (arg == "--dump-ab-no-motion-blur") {
            args.dumpAbNoMotionBlur = true;
        } else if (arg == "--dump-ab-no-dissolve") {
            args.dumpAbNoDissolve = true;
        } else if (arg == "--dump-ab-no-drone") {
            args.dumpAbNoDrone = true;
        } else if (arg == "--drone" || arg.rfind("--drone=", 0) == 0) {
            // 路径可以不给：不给是默认的模型。下一个参数以 - 开头（或者没有了）就当没给
            if (arg.size() > 8) {                    // "--drone=" 是 8 个字符
                args.dronePath = std::string(arg.substr(8));
            } else if (i + 1 < argc && argv[i + 1][0] != '-') {
                args.dronePath = argv[++i];
            } else {
                args.dronePath = kDefaultDroneModel;
                args.droneIsDefault = true;
            }
        } else if (const auto v = valueOf(arg, "drone-size", i, argc, argv)) {
            args.droneSize = real(*v, "drone-size", 0.0, 10.0);
            args.droneSizeGiven = true;
        } else if (const auto v = valueOf(arg, "drone-yaw", i, argc, argv)) {
            args.droneYawDeg = real(*v, "drone-yaw", -360.0, 360.0);
        } else if (const auto v = valueOf(arg, "drone-up", i, argc, argv)) {
            if (*v != "y" && *v != "z") {
                bad("drone-up", "只能是 y 或 z");
            }
            args.droneUp = (*v)[0];
        } else if (arg == "--no-props") {
            args.noProps = true;
        } else if (arg == "--no-model-props") {
            args.noModelProps = true;
        } else if (arg == "--no-image-light") {
            args.noImageLight = true;
        } else if (arg == "--no-specular-env") {
            args.noSpecularEnv = true;
        } else if (arg == "--post") {
            args.post = true;
        } else if (arg == "--no-post") {
            args.noPost = true;
        } else if (arg == "--no-tonemap") {
            args.noToneMap = true;
        } else if (arg == "--no-motion-blur") {
            args.noMotionBlur = true;
        } else if (const auto v = valueOf(arg, "shutter-deg", i, argc, argv)) {
            args.shutterDeg = real(*v, "shutter-deg", 0.0, 360.0);
            args.motionGiven = true;
        } else if (const auto v = valueOf(arg, "motion-samples", i, argc, argv)) {
            const double n = real(*v, "motion-samples", 1.0, 64.0);
            if (n != std::floor(n)) {
                throw std::runtime_error("--motion-samples 要是整数\n");
            }
            args.motionSamples = static_cast<int>(n);
            args.motionGiven = true;
        } else if (const auto v = valueOf(arg, "motion-max-px", i, argc, argv)) {
            args.motionMaxPx = real(*v, "motion-max-px", 0.0, 1000.0);
            args.motionGiven = true;
        } else if (const auto v = valueOf(arg, "dissolve", i, argc, argv)) {
            args.dissolve = real(*v, "dissolve", 0.0, 1.0);
        } else if (const auto v = valueOf(arg, "dissolve-grain", i, argc, argv)) {
            args.dissolveGrain = real(*v, "dissolve-grain", 0.0, 1.0);
            args.dissolveExtraGiven = true;
        } else if (const auto v = valueOf(arg, "dissolve-cell", i, argc, argv)) {
            args.dissolveCell = real(*v, "dissolve-cell", 1.0, 64.0);
            args.dissolveExtraGiven = true;
        } else if (const auto v = valueOf(arg, "bloom-threshold", i, argc, argv)) {
            args.bloomThreshold = real(*v, "bloom-threshold", 0.0, 64.0);
        } else if (const auto v = valueOf(arg, "bloom-knee", i, argc, argv)) {
            args.bloomKnee = real(*v, "bloom-knee", 0.01, 8.0);
        } else if (const auto v = valueOf(arg, "bloom-strength", i, argc, argv)) {
            args.bloomStrength = real(*v, "bloom-strength", 0.0, 4.0);
        } else if (const auto v = valueOf(arg, "light-tau", i, argc, argv)) {
            args.lightTau = real(*v, "light-tau", 0.0, 60.0);
        } else if (const auto v = valueOf(arg, "ambient-scale", i, argc, argv)) {
            args.lightAmbientScale = real(*v, "ambient-scale", 0.0, 3.0);
        } else if (const auto v = valueOf(arg, "sun-scale", i, argc, argv)) {
            args.lightSunScale = real(*v, "sun-scale", 0.0, 3.0);
        } else if (const auto v = valueOf(arg, "metallic-boost", i, argc, argv)) {
            args.metallicBoost = real(*v, "metallic-boost", -1.0, 1.0);
        } else if (const auto v = valueOf(arg, "roughness-scale", i, argc, argv)) {
            args.roughnessScale = real(*v, "roughness-scale", 0.05, 4.0);
        } else if (const auto v = valueOf(arg, "sun", i, argc, argv)) {
            // x,y,z[,强度]
            std::array<double, 4> n = { 0.0, 0.0, 0.0, args.sunStrength };
            size_t start = 0;
            int count = 0;
            for (; count < 4; ++count) {
                const size_t comma = v->find(',', start);
                const std::string_view item = comma == std::string_view::npos ? v->substr(start) : v->substr(start, comma - start);
                n[static_cast<size_t>(count)] = real(item, "sun", -1e3, 1e3);
                if (comma == std::string_view::npos) {
                    break;
                }
                start = comma + 1;
            }
            if (count < 2 || count > 3) {
                bad("sun", "要有 x,y,z 三个数，或者再加一个强度");
            }
            args.sunX = n[0];
            args.sunY = n[1];
            args.sunZ = n[2];
            if (count == 3) {
                args.sunStrength = n[3];
                args.hasSunStrength = true;
                if (!(args.sunStrength >= 0.0)) {
                    bad("sun", "强度不能是负的");
                }
            }
            if (args.sunX * args.sunX + args.sunY * args.sunY + args.sunZ * args.sunZ < 1e-12) {
                bad("sun", "方向不能是零向量");
            }
            args.hasSun = true;
        } else {
            throw std::runtime_error("不认识的参数「" + std::string(arg) + "」\n\n" + kUsage);
        }
    }
    if (args.fly) {
        // 追尾相机的位姿要发给云端，画面才会跟着飞。
        args.poses = true;
    }
    if (!args.fly && (args.scriptFlight || args.manualMode)) {
        throw std::runtime_error(std::string("--script-flight 和 --flight-mode manual 要配 --fly\n\n") + kUsage);
    }
    if (args.flightFixedStep && !args.scriptFlight) {
        throw std::runtime_error(std::string("--flight-fixed-step 要配 --script-flight\n\n") + kUsage);
    }
    if ((args.dumpAbNoMotionBlur || args.dumpAbNoDissolve || args.dumpAbNoDrone) && !args.dumpBeats) {
        throw std::runtime_error(std::string("--dump-ab-no-motion-blur、--dump-ab-no-dissolve、--dump-ab-no-drone 要配 --dump-beats\n\n") + kUsage);
    }
    if (args.dumpAbNoDrone && args.dronePath.empty()) {
        throw std::runtime_error(std::string("--dump-ab-no-drone 要配 --drone\n\n") + kUsage);
    }
    // 溶解噪声（C21）开着 --drone 时默认开；颗粒和格子要配 --drone；留图的第二遍要有溶解噪声可关
    if (args.dissolveExtraGiven && args.dronePath.empty()) {
        throw std::runtime_error(std::string("--dissolve-grain、--dissolve-cell 要配 --drone\n\n") + kUsage);
    }
    if (args.dumpAbNoDissolve && (args.dronePath.empty() || args.dissolve <= 0.0)) {
        throw std::runtime_error(std::string("--dump-ab-no-dissolve 要溶解噪声开着（--drone，--dissolve 大于 0）\n\n") + kUsage);
    }
    if (!args.dronePath.empty() && !args.fly) {
        throw std::runtime_error(std::string("--drone 要配 --fly\n\n") + kUsage);
    }
    if (args.noProps && args.noModelProps) {
        throw std::runtime_error(std::string("--no-props 和 --no-model-props 只能给一个\n\n") + kUsage);
    }
    // 默认的模型按真实大小画，--drone-size 给了就用给的
    if (args.droneIsDefault && !args.droneSizeGiven) {
        args.droneSize = kDefaultDroneSize;
    }
    if (args.dronePath.empty() && (args.noImageLight || args.hasSun)) {
        throw std::runtime_error(std::string("--no-image-light 和 --sun 要配 --drone\n\n") + kUsage);
    }
    if (args.post && args.noPost) {
        throw std::runtime_error(std::string("--post 和 --no-post 只能给一个\n\n") + kUsage);
    }
    // 后处理开着无人机时默认开；不画无人机时 --post 才开
    const bool postOn = args.post || (!args.dronePath.empty() && !args.noPost);
    if (args.noToneMap && !postOn) {
        throw std::runtime_error(std::string("--no-tonemap 要后处理开着（--drone，或者 --post）\n\n") + kUsage);
    }
    if (args.motionGiven && (args.noMotionBlur || !postOn)) {
        throw std::runtime_error(std::string("--shutter-deg、--motion-samples、--motion-max-px 要动态模糊开着（后处理开着，没有 --no-motion-blur）\n\n") + kUsage);
    }
    return args;
}
