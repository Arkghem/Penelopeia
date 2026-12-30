#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// --dump-beats 起:止:目录（G3 的第 6 步）：把第“起”到第“止”拍上屏的画面逐拍存成 PNG
struct BeatDumpSpec {
    int64_t first = 0;      // 拍号从上屏第一个神经帧的那一拍数起，那一拍是 0
    int64_t last = 0;
    std::string dir;        // PNG 和 beats.csv 写在这里；里面已经有留图就报错
};

// 默认的无人机模型（C18b，12 月 15 日本人定）：geoffreycouppey 的 DJI Inspire 2 with Zenmuse X5S，CC BY-NC 4.0。
// 不进仓库，取法见 assets/drone/来源说明.md。路径按仓库的根目录给（命令都是在那里执行的）
constexpr char kDefaultDroneModel[] = "assets/drone/inspire2.glb";
constexpr double kDefaultDroneSize = 0.70;   // 米，水平方向最长的一边：按 13 寸桨算的真实大小（估计）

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
    bool dumpAbNoMotionBlur = false;         // --dump-ab-no-motion-blur：留图的拍再画一遍不做动态模糊的，存成 beat_NNNNNN_off.png
    bool dumpAbNoDissolve = false;           // --dump-ab-no-dissolve：同上，不做溶解噪声的那一遍
    bool dumpAbNoDrone = false;              // --dump-ab-no-drone：同上，不画无人机的那一遍，存成 beat_NNNNNN_bg.png（背景的参照）
    double durationSeconds = 0.0;    // 0：一直跑到 Esc（带 --screenshot 时默认 2 秒）
    std::string source = "mock";     // 写进 client_session.csv 的 source：mock 或 engine
    std::string sessionName = "A4";
    std::string metricsDir;          // 空：不写指标
    bool poses = false;              // 发客户端相机算出的 4 个相对位姿；连上后先发一次重开。默认不发
    bool scriptKeys = false;         // 没有窗口时照 lingbot play 的脚本点按 W
    // 重投影（B4）。开着 --poses 时默认做，帧的位姿由 ACK 的回显给出。
    bool noWarp = false;             // 不做重投影
    bool noPoseLerp = false;         // 不按视频帧插值位姿：隐帧的 4 帧都用隐帧自己的位姿（C15 的对照）
    // 起步的缓冲（B3b，12 月 16 日）。每轮的首块比正常节奏晚 0.37 到 0.8 秒（B1 量到），攒到目标深度就在
    // 那里欠载；重开以后上一轮的剩帧不看
    int startFrames = 17;            // --start-frames：起步攒够 max(目标深度, 这个数) 再放，从最旧的一帧放起；
                                     // 0 是 12 月 16 日以前的规则（只看目标深度，做对照）
    bool noStaleDrop = false;        // --no-stale-drop：重开以后上一轮的剩帧照旧接进缓冲（对照）
    double warpMaxDeg = 10.0;        // 一拍最多转这么多度，要转的更多时只转这么多。C16：从 15 压到 10，窗口里 [ 和 ] 能现场调
    bool warpEdgeFade = true;        // --warp-edge fade|clamp：画外区域边缘雾化淡出（默认）或原样硬拉伸（对照）
    bool hasIntrinsics = false;      // --intrinsics 给了针孔内参；不给用引擎 lake 场景的
    double fx = 0.0;                 // 内参，按 832x464 的像素单位
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    bool scriptLook = false;         // 没有窗口时把相机转到给定的朝向，到了就不再动
    double scriptLookDelaySeconds = 0.1;   // 第一个神经帧上屏多少秒以后开始转
    double scriptLookEverySeconds = 0.0;  // --script-look-every：到了以后隔这么多秒再转同样多一次；0 是只转一次
    uint64_t untilFrame = 0;         // 上屏到这个神经帧（从 0 数）就退出；0 是不设
    double scriptResetSeconds = 0.0; // --script-reset：没有窗口时，第一个神经帧上屏这么多秒以后重开一次，和按 R
                                      // 走同一条路；0 是不设
    std::vector<std::pair<double, double>> scriptPause;   // --script-pause 起:止[,起:止]：没有窗口时，第一个神经帧上屏以后
                                                      // 的这几段时间里替玩家按着空格（秒；B1 量暂停用）。空是不设
    double scriptYawDeg = 0.0;       // 朝向，度：偏航正值向右，俯仰正值向下
    double scriptPitchDeg = 0.0;
    // 飞行（C17，flight/）。不开 --fly 就是步行的相机。
    bool fly = false;                // 机体驱动、追尾相机：位姿由追尾相机算，隐含 --poses
    bool manualMode = false;         // --flight-mode manual：杆量是角速度，不自平；默认是角度模式
    double metersPerU = 0.9;         // --meters-per-u：场景的尺度，极速和相机速度的换算用（长城 0.9，巨石阵 0.58）
    bool noWind = false;             // --no-wind
    bool scriptFlight = false;       // 没有窗口时照脚本飞（flight/FlightInput.h 的 FlightScript），要配 --fly
    bool flightFixedStep = false;    // --flight-fixed-step：离屏的脚本飞行按拍走（每拍正好 1/60 秒），两次运行同一拍上的状态相同
    // 无人机的模型（C18，render/Drone.h）。不给 --drone 就不画无人机。都要配 --fly
    std::string dronePath;           // --drone 路径：.glb；路径不给是默认的模型 kDefaultDroneModel
    bool droneIsDefault = false;     // --drone 没给路径
    bool droneSizeGiven = false;     // --drone-size 给了（不给时默认的模型用 kDefaultDroneSize，别的模型用 0.30）
    double droneSize = 0.30;         // --drone-size：模型在水平方向最长的一边画成多少米；0 用模型原来的尺寸和位置
    double droneYawDeg = 0.0;        // --drone-yaw：先绕模型的竖直轴转多少度（机头不朝模型 +z 的）
    char droneUp = 'y';              // --drone-up y|z：模型的竖直轴是 y（glTF 的规定）还是 z
    bool noProps = false;            // --no-props：桨不画也不转（模型自己的桨停在原地，桨盘也不盖）
    bool noModelProps = false;       // --no-model-props：不转模型自己的桨，回到自己画四个桨叶的做法（对照）

    // 无人机的光照（C19）。都要配 --drone
    bool noImageLight = false;       // --no-image-light：用固定的占位灯光（对照）；默认从上屏的神经帧里解算
    bool hasSun = false;             // --sun：手动给方向光的方向（强度和颜色仍然从画面解算）
    double sunX = 0.0;               // 基准的坐标里指向太阳的方向（x 右、y 下、z 前，重新起飞时的朝向）
    double sunY = 0.0;
    double sunZ = 1.0;
    bool hasSunStrength = false;     // --sun 的第四个数给了
    double sunStrength = 0.0;        // 太阳的强度（辐照度，白的）；给了才用
    double lightTau = 0.5;           // --light-tau：光照在时间上平滑的时间常数，秒
    // 四个现场旋钮的默认值是本人 12 月 30 日带窗口试飞后定的一组（新 pod 的湖场景）。
    double lightAmbientScale = 3.0;  // --ambient-scale：解算的环境光的倍率（窗口里按 Z 减 X 加，现场调）
    double lightSunScale = 1.5;      // --sun-scale：解算的方向光的倍率（窗口里按 C 减 V 加）
    double metallicBoost = 0.3;      // --metallic-boost：金属度的加成（模型的贴图几乎全非金属；窗口里按 B 减 N 加）
    double roughnessScale = 0.3;     // --roughness-scale：粗糙度的缩放，小于 1 更亮（窗口里按 F 减 G 加）
    bool noSpecularEnv = false;      // --no-specular-env：不用镜面环境光（C22，对照）

    // 后处理（C20）：泛光和色调映射，跟着场景通道。开着无人机时默认开；--post 让不画无人机时也开，--no-post 关
    bool post = false;              // --post
    bool noPost = false;            // --no-post
    double bloomThreshold = 0.8;    // --bloom-threshold：软阈值的起点，线性的亮度
    double bloomKnee = 0.4;         // --bloom-knee：软阈值的膝有多宽
    double bloomStrength = 0.15;    // --bloom-strength：泛光加到场景上的比例
    bool noToneMap = false;         // --no-tonemap：合成时不做色调映射（只要泛光）

    // 动态模糊（C20 的后半）：跟着场景通道和后处理，后处理开着时默认开；--shutter-deg 0 或 --no-motion-blur 关
    double shutterDeg = 180.0;      // --shutter-deg：快门的角度，180 是两拍之间的一半
    bool noMotionBlur = false;      // --no-motion-blur
    int motionSamples = 8;          // --motion-samples：沿拖影取几个点
    double motionMaxPx = 40.0;      // --motion-max-px：位移的上限（像素）
    bool motionGiven = false;       // 给过 --shutter-deg、--motion-samples、--motion-max-px 中的一个（要后处理开着）

    // 溶解噪声（C21）：无人机的片元按像素和上屏的神经帧做哈希丢弃（轮廓和桨叶留下来的少，机体内部实心），表面乘一层颗粒。
    // 开着 --drone 时默认开；--dissolve 0 关（走原来的片元着色器，逐字节不变）
    double dissolve = 0.5;         // --dissolve：强度，0 到 1
    double dissolveGrain = 0.12;   // --dissolve-grain：颗粒的幅度
    double dissolveCell = 5.0;     // --dissolve-cell：噪声的格子，目标图的像素
    bool dissolveExtraGiven = false;   // 给过 --dissolve-grain 或 --dissolve-cell（要配 --drone）
};

// 不认识的参数、缺值、越界的值都抛 std::runtime_error，说明是哪个参数。
Args parseArgs(int argc, char** argv);
