#pragma once

#include <cstdint>
#include <string>

struct Args {
    std::string host = "127.0.0.1";
    uint16_t port = 9000;
    uint32_t windowWidth = 832;      // 点，不是像素
    uint32_t windowHeight = 464;
    double bufferMs = 500.0;         // 抖动缓冲的目标深度
    bool validate = false;           // 开 Vulkan 验证层
    bool noHud = false;
    bool headless = false;           // 不开窗口，离屏按 60 Hz 跑完
    std::string screenshotPath;      // 非空：离屏跑完把最后一帧存成 PNG（隐含 --headless）
    double durationSeconds = 0.0;    // 0：一直跑到 Esc（带 --screenshot 时默认 2 秒）
    std::string source = "mock";     // 写进 client_session.csv 的 source：mock 或 engine
    std::string sessionName = "A4";
    std::string metricsDir;          // 空：不写指标
    bool poses = false;              // 发客户端相机算出的 4 个相对位姿；连上后先发一次重开。默认不发
    bool scriptKeys = false;         // 没有窗口时照 lingbot play 的脚本点按 W
};

// 不认识的参数、缺值、越界的值都抛 std::runtime_error，说明是哪个参数。
Args parseArgs(int argc, char** argv);
