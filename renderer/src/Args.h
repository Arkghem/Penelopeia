#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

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
    double durationSeconds = 0.0;    // 0：一直跑到 Esc（带 --screenshot 时默认 2 秒）
    std::string source = "mock";     // 写进 client_session.csv 的 source：mock 或 engine
    std::string sessionName = "A4";
    std::string metricsDir;          // 空：不写指标
    bool poses = false;              // 发客户端相机算出的 4 个相对位姿；连上后先发一次重开。默认不发
    bool scriptKeys = false;         // 没有窗口时照 lingbot play 的脚本点按 W
    // 重投影（B4）。开着 --poses 时默认做，帧的位姿由 ACK 的回显给出。
    bool noWarp = false;             // 不做重投影
    double warpMaxDeg = 15.0;        // 一拍最多转这么多度，要转的更多时只转这么多
    bool hasIntrinsics = false;      // --intrinsics 给了针孔内参；不给用引擎 lake 场景的
    double fx = 0.0;                 // 内参，按 832x464 的像素单位
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    bool scriptLook = false;         // 没有窗口时把相机转到给定的朝向，到了就不再动
    double scriptLookDelaySeconds = 0.1;   // 第一个神经帧上屏多少秒以后开始转
    uint64_t untilFrame = 0;         // 上屏到这个神经帧（从 0 数）就退出；0 是不设
    double scriptYawDeg = 0.0;       // 朝向，度：偏航正值向右，俯仰正值向下
    double scriptPitchDeg = 0.0;
    // 前景（C1）：客户端坐标里的信标（u，x 右、y 下、z 前，开局站的地方是原点）。给了几个画几个，
    // 游戏状态接上以前先拿它调试。
    std::vector<std::array<double, 3>> beacons;
};

// 不认识的参数、缺值、越界的值都抛 std::runtime_error，说明是哪个参数。
Args parseArgs(int argc, char** argv);
