#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// --dump-beats 起:止:目录（G3 的第 6 步）：把第“起”到第“止”拍上屏的画面逐拍存成 PNG
struct BeatDumpSpec {
    int64_t first = 0;      // 拍号从上屏第一个神经帧的那一拍数起，那一拍是 0
    int64_t last = 0;
    std::string dir;        // PNG 和 beats.csv 写在这里；里面已经有留图就报错
};

struct Args {
    std::string host = "127.0.0.1";
    uint16_t port = 9000;
    uint32_t windowWidth = 832;      // 点，不是像素
    uint32_t windowHeight = 464;
    double bufferMs = 500.0;         // 抖动缓冲的目标深度
    bool validate = false;           // 开 Vulkan 验证层
    bool noHud = false;
    std::string fontMonoPath;      // HUD 的等宽字体文件；空：按平台找系统字体，找不到用内置字体
    std::string fontCjkPath;       // HUD 的中文字体文件；空：按平台找系统字体，找不到时 HUD 用英文
    bool headless = false;           // 不开窗口，离屏按 60 Hz 跑完
    std::string screenshotPath;      // 非空：离屏跑完把最后一帧存成 PNG（隐含 --headless）
    std::optional<BeatDumpSpec> dumpBeats;   // 非空：逐拍留图（renderer/src/render/BeatDump.h），隐含 --headless
    double durationSeconds = 0.0;    // 0：一直跑到 Esc（带 --screenshot 时默认 2 秒）
    std::string source = "mock";     // 写进 client_session.csv 的 source：mock 或 engine
    std::string sessionName = "A4";
    std::string metricsDir;          // 空：不写指标
    bool poses = false;              // 发客户端相机算出的 4 个相对位姿；连上后先发一次重开。默认不发
    bool scriptKeys = false;         // 没有窗口时照 lingbot play 的脚本点按 W
    // 重投影（B4）与望远镜（C14）。开着 --poses 时默认做，帧的位姿由 ACK 的回显给出。
    bool noWarp = false;             // 不做重投影
    bool noPoseLerp = false;         // 不按视频帧插值位姿：隐帧的 4 帧都用隐帧自己的位姿（C15 的对照）
    double warpMaxDeg = 10.0;        // 一拍最多转这么多度，要转的更多时只转这么多。C16：从 15 压到 10，窗口里 [ 和 ] 能现场调
    bool warpEdgeFade = true;        // --warp-edge fade|clamp：画外区域雾化淡出（默认）或原样硬拉伸（对照）
    bool noTelescope = false;        // --no-telescope：关掉右键 2× 望远镜（C14）
    double scriptZoom = 1.0;         // --script-zoom 倍率：离屏测试望远镜缩放，默认 1.0（不缩放）
    bool hasIntrinsics = false;      // --intrinsics 给了针孔内参；不给用引擎 lake 场景的
    double fx = 0.0;                 // 内参，按 832x464 的像素单位
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    bool scriptLook = false;         // 没有窗口时把相机转到给定的朝向，到了就不再动
    double scriptLookDelaySeconds = 0.1;   // 第一个神经帧上屏多少秒以后开始转
    uint64_t untilFrame = 0;         // 上屏到这个神经帧（从 0 数）就退出；0 是不设
    double scriptResetSeconds = 0.0; // --script-reset：没有窗口时，第一个神经帧上屏这么多秒以后重开一次，和按 R
                                      // 走同一条路；0 是不设
    double scriptYawDeg = 0.0;       // 朝向，度：偏航正值向右，俯仰正值向下
    double scriptPitchDeg = 0.0;
    // 前景（C1）：客户端坐标里的信标（u，x 右、y 下、z 前，开局站的地方是原点）。给了几个画几个，
    // 游戏状态接上以前先拿它调试。
    std::vector<std::array<double, 3>> beacons;
    // 游戏（C3）：梦里的测绘（docs/游戏提案.md 第三版）。--game 时信标由游戏状态给，--beacon 不理；
    // 隐含 poses：位置和朝向是判定的依据，相机由客户端算
    bool game = false;
    bool groundWalk = false;         // C13 贴地走（--game 默认开；--ground-walk 强制开，--free-fly 强制关）
    bool noPost = false;             // C2 后处理开关（--no-post 关掉，给消融对照用）
    std::optional<uint64_t> seed;    // --seed：布局的种子，每一局都用它；不给就每局随机
    double groundHeight = 3.0;       // --ground：信标的底面在相机下方多远（u）。占位，看了真模型开局的画面再定
    double timeLimitSeconds = 0.0;   // --time-limit：覆盖规则里的限时（秒）；0 是用规则里的。脚本的超时用它调短
    bool autoplay = false;           // --autoplay：脚本自己玩（照着信标的真值走），赢了或输了 2 秒以后退出
    bool instrumentsOnly = false;    // --instruments-only：不画调试面板和输入叠层，只留游戏的仪器面板（按 H 调回来）
};

// 不认识的参数、缺值、越界的值都抛 std::runtime_error，说明是哪个参数。
Args parseArgs(int argc, char** argv);
