#pragma once

// 游戏状态（C3）：梦里的测绘的规则，不依赖 Vulkan 的纯 C++ 库（提案第三版，路线图的 C3）。
//
// 这个库只管精确的那一层：信标放在哪、信号有几格、能不能定位、计时、输赢、走过的路。它不读画面，
// 只吃三样东西：玩家自己的位置和朝向（客户端相机给的）、F 键按没按、现在几点。布局由种子决定，
// 同一个种子加同一条输入流，两次跑出来的状态逐位相同，所以有单元测试，脚本能原样重放一局。
//
// 坐标。地图以落点为原点，出发时的朝向是北；地图坐标是（x 向东，z 向北），画在 HUD 上就是通常的
// 平面地图。客户端的相机坐标是（x 向右，y 向下，z 向前）的右手系：开局站在原点、朝北时，两者在
// 水平面上重合。一局开始时玩家不在原点或者没朝北（start 的参数说的），地图坐标就是“把客户端坐标
// 转到以落点为原点、以出发的朝向为北”；beaconWorld 把信标的位置换回客户端坐标，前景拿它投影。
//
// 角。朝向从北量起、向右转为正，0 到 360 度。目标相对视线的方位差：目标在视线右边为正，−180 到 180。
//
// 规则里的数值都是占位（提案末尾的默认值），集中在 Rules 里：改数值不改结构。
// 三条是提案没写死、这里定的：信号计“取整”读成四舍五入，到信标跟前正好满格；“在视野里”按水平面里的
// 夹角判，不看俯仰，因为信标的底面离相机多高还没有数；“在视野里”看的是画面此刻的朝向（View 的
// viewForward），不是玩家此刻的视线：画面比视线慢（延迟），刚转过头时信标还没画进画面，这会儿按 F 不算。

#include <cstddef>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

#include <glm/glm.hpp>

namespace game {

struct Rules {
    // 信标的布局
    size_t beaconCount = 3;             // 几个信标
    double beaconMinDistance = 20.0;    // 离落点至少这么远（u，水平距离）
    double beaconMaxDistance = 45.0;    // 至多这么远
    double beaconMinSeparation = 25.0;  // 信标之间至少隔这么远
    double groundHeight = 3.0;          // 信标的底面在相机下方多远（u）。占位，看了真模型开局的画面再定

    // 信号计：离最近一个没定位的信标的远近，只给强弱，不给方向
    double signalRadius = 60.0;         // 信号 s = 1 − 距离 / 信号半径，截到 0 到 1
    int signalBars = 8;                 // 几格

    // 显形和定位
    double revealDistance = 20.0;       // 这么近以内显形
    double revealFade = 4.0;            // 透明度从 revealDistance 到 revealDistance − revealFade 线性升到 1
    double telescopeRevealDistance = 32.0; // C14 望远镜开镜时，视野中心锥角内的远距显形半径（u）
    double telescopeRevealFade = 8.0;      // 开镜显形的淡入过渡（32 u → 24 u）
    double telescopeHalfAngleDeg = 22.0;   // 望远镜有效观测半角（水平面）
    double fixDistance = 4.0;           // 这么近以内才能定位
    double fixHalfAngleDeg = 40.0;      // 并且信标在画面里：它的方位和画面朝向的夹角（水平面里）小于这么多度

    // 胜负
    double homeRadius = 6.0;            // 回到落点这么近以内算回来
    double timeLimit = 150.0;           // 从一局开始起算，秒

    // 轨迹图
    double trailSpacing = 0.5;          // 走出这么远才在轨迹上落一个点（u）
    size_t trailMaxPoints = 8192;       // 最多记几个点，记满就不记了
};

// 一局的布局：地图坐标，y 是底面在相机下方多远（向下为正，和客户端坐标一样）
struct Layout {
    std::vector<glm::dvec3> positions;
    uint64_t seed = 0;
    bool fallback = false;              // 没采到满足条件的摆法、用了兜底的（默认的规则下不出现，测试盯着）
};

// 按种子放信标：离落点 20 到 45 u，彼此至少 25 u。同一个种子永远给同一个摆法：随机数只做整数运算
// （splitmix64），距离都按平方比，不用开方和三角函数，Mac 和 Linux 上逐位相同。逐个放，每个最多试 64 次、
// 整体最多 64 轮，都没采到就用均分圆周兜底（默认的规则下走不到，测试盯着）。
Layout layoutForSeed(uint64_t seed, const Rules& rules);

// 玩家此刻的位置和朝向，客户端坐标，只取水平面。forward 是视线的水平方向，不必是单位向量，不能是零向量
struct View {
    double x = 0.0;
    double z = 0.0;
    double forwardX = 0.0;
    double forwardZ = 1.0;
    // 画面此刻朝着的方向：上屏的帧转过了重投影以后对着的方向（camera/Reproject.h 的 foregroundCamera），
    // 信标按它投影。不给（hasViewForward 为假）就当和视线一样。指南针、方位差照旧按视线
    bool hasViewForward = false;
    double viewForwardX = 0.0;
    double viewForwardZ = 1.0;
};

struct Input {
    bool fixHeld = false;               // F 键按着。库自己做上升沿，按住不放只算一次
    bool telescope = false;             // C14 望远镜开镜中（按住鼠标右键）：扩大视野中心锥角内的远距显形
};

enum class Phase {
    Armed,                              // 还没开始：等第一个神经帧上屏。不计时，不能定位
    Playing,
    Won,
    Lost,
};

struct BeaconView {
    double distance = 0.0;              // 到它的水平距离（u）
    double bearingDeg = 0.0;            // 它在视线的哪一边：右为正，−180 到 180
    double seenBearingDeg = 0.0;        // 它在画面的哪一边：相对画面此刻的朝向，右为正。canFix 按它判
    double mapX = 0.0;                  // 它在地图上的位置（u）：轨迹图画已定位的信标用
    double mapZ = 0.0;
    double alpha = 0.0;                 // 透明度，0 到 1。一局结束以后全部显形
    bool fixed = false;
    double fixedAfter = 0.0;            // 定位的那一刻一局已经过了多久（秒）；没定位时没有意义
    bool canFix = false;                // 此刻按 F 能定位
    float glow = 0.5f;                  // 顶部亮带的亮度，随时间呼吸
    glm::vec3 color{ 1.0f, 0.72f, 0.25f };   // 线性的颜色：没定位是琥珀，定位了是绿
};

struct TrailPoint {
    float x = 0.0f;                     // 地图坐标
    float z = 0.0f;
    float signal = 0.0f;                // 走到这儿的时候信号有多强（0 到 1）
};

// 每一拍的结果，HUD 和前景只读它
struct Observation {
    Phase phase = Phase::Armed;
    double elapsed = 0.0;               // 这一局过了多久（秒），没开始是 0；结束以后停在那儿
    double remaining = 0.0;             // 离限时还剩多久
    int signalBars = 0;
    int signalMax = 8;                  // 信号计一共几格
    double signal = 0.0;                // 离最近一个没定位的信标的信号；都定位了是 0
    bool allFixed = false;
    bool fixPrompt = false;             // 有信标此刻能定位，HUD 提示“按 F 定位”
    double nearestPromptDist = -1.0;    // 当前可定位信标的水平距离（u）；不能定位时为 -1
    int signalTrend = 0;                // 信号趋势：+1 逼近、0 持平/已全定位、-1 远离（约 0.6 s 滑动窗口）
    double fixPulseAge = -1.0;          // 距离最近一次定位的秒数（给 C2 扫描波）；未定位过为 -1
    double winPulseAge = -1.0;          // 距离交图胜利的秒数；未胜利为 -1
    double headingDeg = 0.0;            // 朝向，从北量起
    double mapX = 0.0;                  // 玩家在地图上的位置
    double mapZ = 0.0;
    double homeDistance = 0.0;
    double homeBearingDeg = 0.0;        // 落点在视线的哪一边
    bool atHome = false;                // 已经在落点的范围里，指南针不画针
    double distanceWalked = 0.0;        // 这一局走了多远（u）
    std::vector<BeaconView> beacons;    // 和 Layout 的下标对上
};

class Game {
public:
    explicit Game(uint64_t seed, const Rules& rules = {});
    // 摆法由调用方给（地图坐标），种子只是个记号：单元测试和脚本的通关用。restart(seed) 以后换回按种子摆
    Game(uint64_t seed, std::vector<glm::dvec3> beaconPositions, const Rules& rules = {});

    // 第一个神经帧上屏时调用：计时从这一刻起，落点是此刻站的地方，北是此刻的朝向
    void start(const View& view, double nowSeconds);

    // 换种子开新局（按 R，或者引擎自己在一局中间重开了）：回到没开始的状态，轨迹、距离、定位都清掉
    void restart(uint64_t seed);

    // 每拍调用。没开始时只跟着记位置，不计时、不能定位；结束以后判定不再变，亮带继续呼吸
    const Observation& update(const View& view, const Input& input, double nowSeconds);

    const Observation& observation() const;
    const Layout& layout() const;
    const Rules& rules() const;
    uint64_t seed() const;
    const std::vector<TrailPoint>& trail() const;

    // 信标在客户端坐标里的位置：底面的中心，柱子从它往 −y 长（render/Foreground.h 的约定）
    glm::dvec3 beaconWorld(size_t index) const;
    // 落点在客户端坐标里的位置（y 是 0）
    glm::dvec3 homeWorld() const;
    // 任意一点从客户端坐标换到地图坐标
    glm::dvec2 mapOf(double x, double z) const;

private:
    void resetRound();                                 // 一局归零，布局不动
    void observe(const View& view, bool telescope, double nowSeconds);
    double signalAt(double mapX, double mapZ) const;   // 地图上这一点离最近一个没定位的信标的信号

    Rules m_rules;
    uint64_t m_seed = 0;
    Layout m_layout;
    Phase m_phase = Phase::Armed;
    double m_startTime = 0.0;           // nowSeconds 的量纲
    double m_lastFixNow = -1.0;         // 最近一次定位时的 nowSeconds；未定位为 -1
    double m_winNow = -1.0;             // 交图胜利时的 nowSeconds；未赢为 -1
    glm::dvec2 m_home{ 0.0 };           // 落点，客户端坐标
    glm::dvec2 m_north{ 0.0, 1.0 };     // 出发时的朝向，客户端坐标里的单位向量（x、z）
    glm::dvec2 m_lastPosition{ 0.0 };   // 上一拍的位置，地图坐标
    bool m_fixHeld = false;
    std::vector<bool> m_fixed;
    std::vector<double> m_fixedAfter;
    std::vector<TrailPoint> m_trail;
    std::deque<std::pair<double, double>> m_signalWindow; // (elapsed, signal)，给信号趋势箭头用
    double m_distanceWalked = 0.0;
    Observation m_observation;
};

// 线性的颜色
constexpr glm::vec3 kBeaconColor{ 1.0f, 0.72f, 0.25f };     // 没定位：琥珀
constexpr glm::vec3 kFixedColor{ 0.30f, 0.95f, 0.45f };     // 定位了：绿
constexpr glm::vec3 kHomeColor{ 0.35f, 0.88f, 1.0f };       // 归航落点光柱：青白

} // namespace game
