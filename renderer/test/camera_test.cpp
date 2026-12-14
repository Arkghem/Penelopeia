// camera_test：客户端相机的单元测试。不开窗口、不用 GPU，时间由测试给。
//
//   1. 引擎的单步公式：纯 yaw 是绕 y 转 11.25°，纯 forward 平移 (0,0,1)，E 键是 (0,−1,0)，
//      混合输入按模长归一，时间减半角度和平移都减半。俯仰之后转向：按引擎的结构右乘，右轴会翘起来
//      （地平线歪 45°），客户端相机不歪
//   2. 平移的弹簧：30、60、144 Hz 下位置一致；到 98% 用 settleSeconds；不超调；松手就停；
//      Shift 是步行的两倍；W 沿 +z，D 沿 +x，E 沿 −y；卡住以后的一拍不猛冲
//   3. 转向：慢的鼠标按灵敏度走，快的卡在上限上，停手就停；斜着快转合起来的角速度不超上限；
//      俯仰到 ±45° 停住；方向和引擎的映射一致
//   4. 窗口：4 个位姿的乘积等于首尾两点的相对变换；静止时是单位矩阵；窗口比历史长时只取有的那段；
//      转得太快和平移太大时被限到引擎的界；reset 之后从单位矩阵重新开始
//   5. 引擎相机的记录：ACK 的回显按 chunk 累乘，一轮的第一个 chunk 从单位矩阵起算，帧号对到隐帧；
//      没带回显的 chunk 之后位姿未知；重开中止的 chunk 不算。相机归零时记下归零前的位姿，
//      和上一轮的帧比的时候把相机换回那一轮的基准
//   6. 重投影（只做旋转）：lake 的内参是上游文件里的那四个数；位姿一样时不做；向右转 θ 时画面中心的来源是
//      cx + fx·tan θ，向下看是 cy + fy·tan φ（手算的期望，钉住方向）；平移不参与；落在帧相机背后的射线
//      没有来源；超过上限的转角被钳到上限，绕的是同一个轴
//
// 退出码：0 = 全部通过；非 0 = 失败，失败项打印到 stderr，带行号。
//
// `penelopeia_camera_test delta`：从标准输入读每行 7 个数（forward strafe vertical pitch yaw roll
// seconds），每行打出引擎公式的 16 个数（行主序的 JSON 数组）。
// `penelopeia_camera_test constants`：打出一行 JSON，相机的常数和默认配置。
// `penelopeia_camera_test warp`：从标准输入读每行 38 个数（帧的位姿 16 个、玩家相机的位姿 16 个，都是
// 行主序；fx fy cx cy；输出像素 u v），每行打出一行 JSON：这个输出像素取自源帧的 (u, v)，射线落在
// 帧相机背后时 behind 为真。不钳制，差角再小也算。
// 三个都是给 mock/test_camera_cpp.py 用的：它拿引擎自己的规划器、内参和射线公式来对拍。

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "Clock.h"
#include "camera/Camera.h"
#include "camera/EngineTrack.h"
#include "camera/Reproject.h"
#include "net/Wire.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const char* what, int line) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, what);
    }
}
#define CHECK(cond, msg) check((cond), (msg), __LINE__)

namespace keys = wire::keys;                      // 按键位

constexpr int64_t kTickNs = kNsPerSecond / 60;      // 60 Hz 的一拍
constexpr int64_t kStartNs = 10 * kNsPerSecond;     // 不从 0 开始，免得 0 被当成“没有”

// 一拍是整数纳秒，不是精确的 1/60 秒。和“走了多少秒”成比例的期望值差出百万分之几度，放到 1e-5。
constexpr double kLoose = 1e-5;

bool near(double a, double b, double eps = 1e-9) {
    return std::abs(a - b) <= eps;
}

// 行主序的 16 个数和一个 4×4 逐项比
void expectMat(const glm::dmat4& got, const double* want, double eps, const char* what, int line) {
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            check(near(got[col][row], want[row * 4 + col], eps), what, line);
        }
    }
}
#define EXPECT_MAT(got, want, eps, msg) expectMat((got), (want), (eps), (msg), __LINE__)

// 两个 4×4 逐项比
void expectSame(const glm::dmat4& got, const glm::dmat4& want, double eps, const char* what, int line) {
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            check(near(got[col][row], want[col][row], eps), what, line);
        }
    }
}
#define EXPECT_SAME(got, want, eps, msg) expectSame((got), (want), (eps), (msg), __LINE__)

const double kS = std::sin(glm::radians(11.25));    // 一个隐帧满轴时转 11.25°
const double kC = std::cos(glm::radians(11.25));

// 没有滚转的朝向 Ry(yaw)·Rx(−pitch) 的旋转部分，行主序。手算的期望值，独立于 Camera.cpp：
//   [ cy  −sy·sp  sy·cp ]
//   [  0     cp     sp  ]
//   [ −sy  −cy·sp  cy·cp ]
std::array<double, 16> level(double yawDeg, double pitchDeg) {
    const double cy = std::cos(glm::radians(yawDeg)), sy = std::sin(glm::radians(yawDeg));
    const double cp = std::cos(glm::radians(pitchDeg)), sp = std::sin(glm::radians(pitchDeg));
    return { cy, -sy * sp, sy * cp, 0.0,
             0.0, cp, sp, 0.0,
             -sy, -cy * sp, cy * cp, 0.0,
             0.0, 0.0, 0.0, 1.0 };
}

// 行主序的 16 个数换成 dmat4，第四列（位置）换成给定的
glm::dmat4 mat4Of(const std::array<double, 16>& rows, const glm::dvec3& position = { 0.0, 0.0, 0.0 }) {
    glm::dmat4 m(1.0);
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            m[col][row] = rows[static_cast<size_t>(row * 4 + col)];
        }
    }
    m[3] = glm::dvec4(position, 1.0);
    return m;
}

// 一个像素（像素中心在 +0.5 的连续坐标）在相机里的射线，不归一化
glm::dvec3 rayThrough(const cam::Intrinsics& k, const glm::dvec2& pixel) {
    return glm::dvec3((pixel.x - k.cx) / k.fx, (pixel.y - k.cy) / k.fy, 1.0);
}

struct Run {
    cam::ClientCamera camera;
    int64_t endNs;
};

// 相机按 hz 走 seconds 秒，一直按着 keys，每拍鼠标移动 dx、dy 像素。第一拍只记起点。
Run run(int hz, double seconds, uint16_t keys, float dx = 0.0f, float dy = 0.0f,
        const cam::Config& config = {}) {
    Run out{ cam::ClientCamera(config), kStartNs };
    out.camera.update(out.endNs, 0, 0, 0);
    const int64_t dt = kNsPerSecond / hz;
    const int ticks = static_cast<int>(seconds * hz + 0.5);
    for (int i = 0; i < ticks; ++i) {
        out.endNs += dt;
        out.camera.update(out.endNs, keys, dx, dy);
    }
    return out;
}

glm::dmat4 product(const std::array<glm::dmat4, cam::kSlots>& poses) {
    glm::dmat4 p(1.0);
    for (const glm::dmat4& pose : poses) {
        p = p * pose;
    }
    return p;
}

bool isIdentity(const glm::dmat4& m, double eps = 1e-12) {
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            if (!near(m[col][row], col == row ? 1.0 : 0.0, eps)) {
                return false;
            }
        }
    }
    return true;
}

int constantsMode() {
    const cam::Config c;
    // %.17g 把 double 原样打出来，Python 那边读回同一个值
    std::printf("{\"k_slots\":%d, \"slot_seconds\":%.17g, \"slot_max_deg\":%.17g, \"deg_per_second\":%.17g, "
                "\"mouse_deg_per_pixel\":%.17g, \"mouse_pixels_per_full_rate\":%.17g, "
                "\"max_deg_per_second\":%.17g, \"key_deg_per_second\":%.17g, \"pitch_limit_deg\":%.17g, "
                "\"settle_seconds\":%.17g, \"walk_scale\":%.17g, \"run_scale\":%.17g, "
                "\"lake_fx\":%.17g, \"lake_fy\":%.17g, \"lake_cx\":%.17g, \"lake_cy\":%.17g}\n",
                cam::kSlots, cam::kSlotSeconds, cam::kSlotMaxDeg, cam::kDegPerSecond, c.mouseDegPerPixel,
                cam::kMousePixelsPerFullRate, c.maxDegPerSecond, c.keyDegPerSecond, c.pitchLimitDeg,
                c.settleSeconds, c.walkScale, c.runScale,
                cam::kLakeIntrinsics.fx, cam::kLakeIntrinsics.fy, cam::kLakeIntrinsics.cx, cam::kLakeIntrinsics.cy);
    return 0;
}

int warpMode() {
    constexpr int kNumbers = 38;     // 帧的位姿 16、相机的位姿 16、fx fy cx cy、u v
    const cam::ReprojectConfig noClamp{ .maxDeg = 180.0, .epsilonDeg = 0.0 };
    while (true) {
        double v[kNumbers];
        int got = 0;
        while (got < kNumbers) {
            const int r = std::scanf("%lf", &v[got]);
            if (r == 0) {
                std::fprintf(stderr, "warp：这一行的第 %d 个数读不懂（每行 %d 个数）\n", got + 1, kNumbers);
                return 1;
            }
            if (r == EOF) {
                break;
            }
            ++got;
        }
        if (got == 0) {
            break;                   // 输入到头了
        }
        if (got != kNumbers) {
            std::fprintf(stderr, "warp：每行要 %d 个数，只读到 %d 个\n", kNumbers, got);
            return 1;
        }
        std::array<double, 16> rows{};
        for (int i = 0; i < 16; ++i) {
            rows[static_cast<size_t>(i)] = v[i];
        }
        const glm::dmat4 frameC2w = mat4Of(rows);
        for (int i = 0; i < 16; ++i) {
            rows[static_cast<size_t>(i)] = v[16 + i];
        }
        const glm::dmat4 cameraC2w = mat4Of(rows);
        const cam::Intrinsics k{ v[32], v[33], v[34], v[35] };
        const cam::Warp w = *cam::reproject(frameC2w, cameraC2w, noClamp);
        const std::optional<glm::dvec2> src = cam::sourcePixel(w, k, glm::dvec2(v[36], v[37]));
        if (src.has_value()) {
            std::printf("{\"u\":%.17g, \"v\":%.17g, \"behind\":false, \"asked_deg\":%.17g}\n",
                        src->x, src->y, w.askedDeg);
        } else {
            std::printf("{\"u\":null, \"v\":null, \"behind\":true, \"asked_deg\":%.17g}\n", w.askedDeg);
        }
    }
    return 0;
}

int deltaMode() {
    double v[7];
    while (std::scanf("%lf %lf %lf %lf %lf %lf %lf", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6]) == 7) {
        cam::Axes axes;
        axes.forward = v[0];
        axes.strafe = v[1];
        axes.vertical = v[2];
        axes.pitch = v[3];
        axes.yaw = v[4];
        axes.roll = v[5];
        float m[16];
        cam::toRowMajor(cam::deltaFromAxes(axes, v[6]), m);
        std::printf("[");
        for (int i = 0; i < 16; ++i) {
            // float32 用 9 位有效数字打出来能原样读回去
            std::printf("%s%.9g", i ? "," : "", static_cast<double>(m[i]));
        }
        std::printf("]\n");
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "delta") {
        return deltaMode();
    }
    if (argc > 1 && std::string(argv[1]) == "constants") {
        return constantsMode();
    }
    if (argc > 1 && std::string(argv[1]) == "warp") {
        return warpMode();
    }

    // ---- 1. 引擎的单步公式 ----
    {
        const double wantYaw[16] = { kC, 0.0, kS, 0.0, 0.0, 1.0, 0.0, 0.0, -kS, 0.0, kC, 0.0, 0.0, 0.0, 0.0, 1.0 };
        EXPECT_MAT(cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 0.25), wantYaw, 1e-12,
                   "满轴的 yaw 是绕 y 转 11.25°，视线转向 +x，没有平移");

        const double wantPitch[16] = { 1.0, 0.0, 0.0, 0.0, 0.0, kC, kS, 0.0, 0.0, -kS, kC, 0.0, 0.0, 0.0, 0.0, 1.0 };
        EXPECT_MAT(cam::deltaFromAxes(cam::Axes{ .pitch = 1.0 }, 0.25), wantPitch, 1e-12,
                   "满轴的 pitch 是 Rx(−11.25°)：视线转向 +y，向下");

        const double wantRoll[16] = { kC, -kS, 0.0, 0.0, kS, kC, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0 };
        EXPECT_MAT(cam::deltaFromAxes(cam::Axes{ .roll = 1.0 }, 0.25), wantRoll, 1e-12,
                   "满轴的 roll 是绕 z 转 11.25°");

        const glm::dvec4 tForward = cam::deltaFromAxes(cam::Axes{ .forward = 1.0 }, 0.25)[3];
        CHECK(near(tForward.x, 0.0) && near(tForward.y, 0.0) && near(tForward.z, 1.0), "forward 平移 (0,0,1)");
        const glm::dvec4 tStrafe = cam::deltaFromAxes(cam::Axes{ .strafe = 1.0 }, 0.25)[3];
        CHECK(near(tStrafe.x, 1.0) && near(tStrafe.y, 0.0) && near(tStrafe.z, 0.0), "strafe 平移 (1,0,0)");
        const glm::dvec4 tUp = cam::deltaFromAxes(cam::Axes{ .vertical = 1.0 }, 0.25)[3];
        CHECK(near(tUp.x, 0.0) && near(tUp.y, -1.0) && near(tUp.z, 0.0), "vertical 平移 (0,−1,0)：向上升");

        // pitch 和 yaw 都满：旋转轴向量 (1, 1, 0) 按模长归一，各转 11.25/√2°，还是 Ry·Rx 的结构
        const double each = 11.25 / std::sqrt(2.0);
        const std::array<double, 16> wantBoth = level(each, each);
        EXPECT_MAT(cam::deltaFromAxes(cam::Axes{ .pitch = 1.0, .yaw = 1.0 }, 0.25), wantBoth.data(), 1e-12,
                   "pitch 和 yaw 都满：旋转轴向量按模长归一");
        const glm::dvec4 tBoth = cam::deltaFromAxes(cam::Axes{ .forward = 1.0, .strafe = 1.0 }, 0.25)[3];
        CHECK(near(tBoth.x, 1.0 / std::sqrt(2.0)) && near(tBoth.z, 1.0 / std::sqrt(2.0)) && near(tBoth.y, 0.0),
              "forward 和 strafe 都满：平移按模长归一");

        const std::array<double, 16> wantHalf = level(5.625, 0.0);
        EXPECT_MAT(cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 0.125), wantHalf.data(), 1e-12,
                   "时间减半，角度也减半");
        CHECK(near(cam::deltaFromAxes(cam::Axes{ .forward = 1.0 }, 0.125)[3].z, 0.5), "时间减半，平移也减半");
        EXPECT_MAT(cam::deltaFromAxes(cam::Axes{ .yaw = 0.5 }, 0.25), wantHalf.data(), 1e-12,
                   "轴减半，角度也减半");

        // 时间放大到两倍（引擎的 time_scale）：旋转跟着放大，平移放大以后再限一次模长
        const glm::dmat4 doubled = cam::deltaFromAxes(cam::Axes{ .forward = 1.0, .yaw = 1.0 }, 0.5);
        CHECK(near(doubled[3].z, 1.0) && near(doubled[3].x, 0.0), "时间放大一倍：平移放大后还是最多 1");
        CHECK(near(cam::rotationBetweenDeg(glm::dmat4(1.0), doubled), 22.5, 1e-9), "时间放大一倍：转角是 22.5°");

        float flat[16];
        cam::toRowMajor(cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 0.25), flat);
        for (int i = 0; i < 16; ++i) {
            CHECK(near(flat[i], wantYaw[i], 1e-7), "toRowMajor 是行主序的 16 个数");
        }

        // 俯仰之后转向。引擎的结构是每一步右乘在相机自己身上（c2w_new = c2w_old @ delta）。
        glm::dmat4 engineStyle(1.0);
        for (int i = 0; i < 8; ++i) {       // 俯视 45°
            engineStyle = engineStyle * cam::deltaFromAxes(cam::Axes{ .pitch = 0.5 }, 0.25);
        }
        CHECK(near(cam::lookOf(engineStyle).pitchDeg, 45.0) && near(cam::lookOf(engineStyle).yawDeg, 0.0),
              "引擎的结构：pitch 为正是向下");
        CHECK(near(glm::dvec3(engineStyle[0]).y, 0.0), "只俯仰时右轴是水平的");
        for (int i = 0; i < 8; ++i) {       // 再右转 90°
            engineStyle = engineStyle * cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 0.25);
        }
        CHECK(std::abs(glm::dvec3(engineStyle[0]).y) > 0.3,
              "引擎的结构：俯视 45° 再右转 90°，右轴翘起来，地平线歪 45°");
        CHECK(near(cam::lookOf(engineStyle).yawDeg, 90.0) && near(cam::lookOf(engineStyle).pitchDeg, 0.0),
              "引擎的结构：视线倒是回到了水平");

        // 客户端相机做同样的操作：偏航绕世界的竖直轴，俯仰留着，不歪
        cam::ClientCamera camera;
        int64_t t = kStartNs;
        camera.update(t, 0, 0, 0);
        for (int i = 0; i < 60; ++i) {      // ArrowUp 一秒：俯视 45°
            t += kTickNs;
            camera.update(t, keys::kUp, 0.0f, 0.0f);
        }
        CHECK(near(camera.look().pitchDeg, 45.0, kLoose), "ArrowUp 一秒俯视 45°，位置没动");
        CHECK(near(camera.position().z, 0.0) && near(camera.position().x, 0.0), "转向不平移");
        for (int i = 0; i < 120; ++i) {     // ArrowRight 两秒：右转 90°
            t += kTickNs;
            camera.update(t, keys::kRight, 0.0f, 0.0f);
        }
        CHECK(near(camera.look().yawDeg, 90.0, kLoose) && near(camera.look().pitchDeg, 45.0, kLoose),
              "客户端相机：转了 90° 之后还在俯视 45°");
        CHECK(near(glm::dvec3(camera.pose()[0]).y, 0.0), "右轴一直是水平的：没有滚转");
        const std::array<double, 16> wantTurned = level(90.0, 45.0);
        EXPECT_MAT(camera.pose(), wantTurned.data(), kLoose, "朝向是 Ry(90°)·Rx(−45°)，位置没动");
        const cam::Look readBack = cam::lookOf(camera.pose());
        CHECK(near(readBack.yawDeg, 90.0, kLoose) && near(readBack.pitchDeg, 45.0, kLoose),
              "lookOf 从位姿读回同样的朝向");
        // 锚点到这个位姿的转角：旋转矩阵的迹是 0 + cos45° + 0
        const double wantAngle = glm::degrees(std::acos((std::sqrt(0.5) - 1.0) / 2.0));
        CHECK(near(cam::rotationBetweenDeg(glm::dmat4(1.0), camera.pose()), wantAngle, kLoose),
              "rotationBetweenDeg 是两个位姿之间的转角");
        CHECK(near(cam::rotationBetweenDeg(camera.pose(), camera.pose()), 0.0), "到自己身上的转角是 0");
    }

    // ---- 2. 平移的弹簧 ----
    {
        const Run a = run(30, 2.0, keys::kW);
        const Run b = run(60, 2.0, keys::kW);
        const Run c = run(144, 2.0, keys::kW);
        CHECK(near(a.camera.position().z, b.camera.position().z, 1e-6) &&
              near(b.camera.position().z, c.camera.position().z, 1e-6),
              "30、60、144 Hz 下两秒后走到同一个位置");
        // 步行是每 0.25 秒 0.5，也就是每秒 2；临界阻尼起步少走的量是 2/ω 秒
        const double omega = 5.834 / 0.25;
        CHECK(near(b.camera.position().z, 2.0 * (2.0 - 2.0 / omega), 1e-6), "两秒走的距离和解析解一致");
        CHECK(near(b.camera.axes().forward, 0.5) && near(b.camera.position().x, 0.0) &&
              near(b.camera.position().y, 0.0),
              "稳态是步行的 0.5，只沿 +z 走");

        const Run atSettle = run(60, 0.25, keys::kW);
        CHECK(std::abs(atSettle.camera.axes().forward - 0.98 * 0.5) < 0.005, "settleSeconds 的时候到了 98%");
        CHECK(atSettle.camera.position().z > 0.3 && atSettle.camera.position().z < 0.36,
              "前 0.25 秒走的距离也和解析解一致（约 0.33）");

        double peak = 0.0;
        cam::ClientCamera longRun;
        int64_t t = kStartNs;
        longRun.update(t, 0, 0, 0);
        for (int i = 0; i < 180; ++i) {
            t += kTickNs;
            longRun.update(t, keys::kW, 0.0f, 0.0f);
            peak = std::max(peak, longRun.axes().forward);
        }
        CHECK(peak <= 0.5 + 1e-9, "临界阻尼不超调");

        cam::ClientCamera release;
        t = kStartNs;
        release.update(t, 0, 0, 0);
        for (int i = 0; i < 60; ++i) {
            t += kTickNs;
            release.update(t, keys::kW, 0.0f, 0.0f);
        }
        for (int i = 0; i < 15; ++i) {
            t += kTickNs;
            release.update(t, 0, 0.0f, 0.0f);
        }
        CHECK(std::abs(release.axes().forward) < 0.011, "松手 settleSeconds 之后落到 2% 以内");
        const double zWhenReleased = release.position().z;
        for (int i = 0; i < 60; ++i) {
            t += kTickNs;
            release.update(t, 0, 0.0f, 0.0f);
        }
        // 松手后的余差是 (1 + ωt)·e^(−ωt)，再多走的量不到 0.01
        CHECK(release.position().z > zWhenReleased && release.position().z - zWhenReleased < 0.01,
              "松手之后只再多走一小段就停住");

        const Run sprint = run(60, 2.0, keys::kW | keys::kShift);
        CHECK(near(sprint.camera.axes().forward, 1.0), "按 Shift 是奔跑的 1.0");
        CHECK(near(sprint.camera.position().z, 2.0 * b.camera.position().z), "跑同样久走两倍远");

        const Run forward = run(60, 1.0, keys::kW);
        CHECK(forward.camera.position().z > 1.7, "W 向前，+z");
        CHECK(near(run(60, 1.0, keys::kS).camera.position().z, -forward.camera.position().z), "S 向后");
        CHECK(run(60, 1.0, keys::kD).camera.position().x > 1.7, "D 向右，+x");
        CHECK(run(60, 1.0, keys::kA).camera.position().x < -1.7, "A 向左");
        CHECK(run(60, 1.0, keys::kE).camera.position().y < -1.7, "E 向上升，−y");
        CHECK(run(60, 1.0, keys::kQ).camera.position().y > 1.7, "Q 向下降，+y");

        // 转向以后再走：平移写在相机的坐标系里，沿着视线走
        cam::ClientCamera turned;
        t = kStartNs;
        turned.update(t, 0, 0, 0);
        for (int i = 0; i < 120; ++i) {
            t += kTickNs;
            turned.update(t, keys::kRight, 0.0f, 0.0f);
        }
        for (int i = 0; i < 60; ++i) {
            t += kTickNs;
            turned.update(t, keys::kW, 0.0f, 0.0f);
        }
        CHECK(turned.position().x > 1.7 && std::abs(turned.position().z) < 1e-5,
              "朝右（+x）以后按 W，沿 +x 走");

        // 卡住以后追上来的一拍最多按 100 毫秒算
        cam::ClientCamera stalled;
        t = kStartNs;
        stalled.update(t, 0, 0, 0);
        t += kNsPerSecond;
        stalled.update(t, keys::kW, 0.0f, 0.0f);
        CHECK(stalled.position().z > 0.0 && stalled.position().z < 0.2, "卡住一秒以后的一拍不猛冲");
    }

    // ---- 3. 转向 ----
    {
        const float fast = 2000.0f / 60.0f;      // 每秒 2000 像素
        const Run capped = run(60, 1.0, 0, fast, 0.0f);
        CHECK(near(capped.camera.look().yawDeg, 45.0, kLoose), "快鼠标卡在上限上：一秒转 45°");
        CHECK(near(capped.camera.position().z, 0.0), "只动鼠标不平移");
        cam::ClientCamera after;
        int64_t t = kStartNs;
        after.update(t, 0, 0, 0);
        for (int i = 0; i < 60; ++i) {
            t += kTickNs;
            after.update(t, 0, fast, 0.0f);
        }
        const double yawWhenStopped = after.look().yawDeg;
        for (int i = 0; i < 30; ++i) {
            t += kTickNs;
            after.update(t, 0, 0.0f, 0.0f);
        }
        CHECK(near(after.look().yawDeg, yawWhenStopped), "停手之后不再转：超出的位移丢掉，不排队");

        const Run slow = run(60, 1.0, 0, 400.0f / 60.0f, 0.0f);
        CHECK(near(slow.camera.look().yawDeg, 15.0, kLoose), "慢鼠标按灵敏度走：每秒 400 像素是 15°/秒");
        const Run diagonal = run(60, 1.0, 0, fast, fast);
        CHECK(near(diagonal.camera.look().yawDeg, 45.0 / std::sqrt(2.0), kLoose) &&
              near(diagonal.camera.look().pitchDeg, -45.0 / std::sqrt(2.0), kLoose),
              "斜着快转：合起来的角速度是 45°/秒，鼠标往下 pitch 为负");

        // 鼠标和方向键合起来也不能超过上限
        const Run both = run(60, 1.0, keys::kRight, fast, 0.0f);
        CHECK(near(both.camera.look().yawDeg, 45.0, kLoose), "鼠标和方向键同时转，还是 45°/秒");

        const Run limit = run(60, 10.0, keys::kUp);
        CHECK(near(limit.camera.look().pitchDeg, 45.0), "俯仰到 +45° 停住");
        const Run back = run(60, 2.0, keys::kDown);
        CHECK(near(back.camera.look().pitchDeg, -45.0), "到 −45° 停住");
        // 到了限幅以后继续按，不再累加；松开再往回走能走
        cam::ClientCamera bounce = limit.camera;
        for (int i = 0; i < 60; ++i) {
            bounce.update(limit.endNs + (i + 1) * kTickNs, keys::kUp, 0.0f, 0.0f);
        }
        CHECK(near(bounce.look().pitchDeg, 45.0), "到了 +45° 再按也不多转");
        for (int i = 0; i < 60; ++i) {
            bounce.update(limit.endNs + (60 + i + 1) * kTickNs, keys::kDown, 0.0f, 0.0f);
        }
        CHECK(near(bounce.look().pitchDeg, 0.0, kLoose), "松开再往下按，能回到水平");

        CHECK(run(60, 1.0, keys::kRight).camera.look().yawDeg > 44.9, "ArrowRight 向右转，yaw 为正");
        CHECK(run(60, 1.0, keys::kLeft).camera.look().yawDeg < -44.9, "ArrowLeft 向左");
        CHECK(run(60, 1.0, keys::kUp).camera.look().pitchDeg > 44.9, "ArrowUp 的 pitch 为正，和引擎一样");
        CHECK(run(60, 1.0, keys::kDown).camera.look().pitchDeg < -44.9, "ArrowDown 的 pitch 为负");
        CHECK(run(60, 1.0, 0, 0.0f, 400.0f / 60.0f).camera.look().pitchDeg < -14.9,
              "鼠标往下 pitch 为负，和引擎一样");
        CHECK(near(run(60, 1.0, keys::kRight).camera.axes().yaw, 1.0, 1e-4), "axes() 报出满轴的 yaw");
        CHECK(near(run(60, 1.0, 0, fast, 0.0f).camera.axes().yaw, 1.0, 1e-4), "快鼠标也是满轴");
        CHECK(near(run(60, 1.0, 0, 0.0f, 0.0f).camera.axes().yaw, 0.0), "不转的时候 axes() 的 yaw 是 0");

        // yaw 过了 ±180° 就绕回来，不会无限累加
        const Run wrapped = run(60, 5.0, keys::kRight);      // 225°
        CHECK(near(wrapped.camera.look().yawDeg, -135.0, kLoose), "yaw 绕回 (−180°, 180°]");
    }

    // ---- 4. 窗口 ----
    {
        // 乘积等于首尾两点的相对变换：两台一样的相机，一台在 t1 停下，另一台边走边转又过了一秒
        cam::ClientCamera stopped;
        int64_t t = kStartNs;
        stopped.update(t, 0, 0, 0);
        cam::ClientCamera moving = stopped;
        for (int i = 0; i < 60; ++i) {      // 先直走一秒
            t += kTickNs;
            stopped.update(t, keys::kW, 0.0f, 0.0f);
            moving.update(t, keys::kW, 0.0f, 0.0f);
        }
        const int64_t t1 = t;
        for (int i = 0; i < 60; ++i) {
            t += kTickNs;
            moving.update(t, keys::kW | keys::kRight, 0.0f, 0.0f);
        }
        const std::array<glm::dmat4, cam::kSlots> poses = moving.windowPoses(t1, t);
        EXPECT_SAME(product(poses), glm::inverse(stopped.pose()) * moving.pose(), 1e-9,
                    "4 个位姿连乘等于首尾两点的相对变换");
        for (const glm::dmat4& pose : poses) {
            CHECK(near(cam::rotationBetweenDeg(glm::dmat4(1.0), pose), 11.25, kLoose),
                  "边走边右转一秒：每个位姿转 11.25°，正好是引擎的界，没被限");
            CHECK(glm::length(glm::dvec3(pose[3])) > 0.1, "每个位姿都带着那一段的平移");
        }
        // 换一个起点：窗口取后半秒，乘积就是后半秒的相对变换
        const int64_t t1half = t1 + 30 * kTickNs;
        cam::ClientCamera mid = stopped;
        for (int i = 0; i < 30; ++i) {
            mid.update(t1 + (i + 1) * kTickNs, keys::kW | keys::kRight, 0.0f, 0.0f);
        }
        EXPECT_SAME(product(moving.windowPoses(t1half, t)), glm::inverse(mid.pose()) * moving.pose(), 1e-9,
                    "窗口不从历史起点算也行：乘积还是首尾两点的相对变换");
        EXPECT_SAME(product(moving.windowPoses(t1, t1half)), glm::inverse(stopped.pose()) * mid.pose(), 1e-9,
                    "窗口不结束在现在也行");

        const Run idle = run(60, 2.0, 0);
        for (const glm::dmat4& pose : idle.camera.windowPoses(kStartNs, idle.endNs)) {
            CHECK(isIdentity(pose), "一直不动：4 个位姿都是单位矩阵");
        }

        // 窗口比历史长：只取有的那一段，四等分还是铺在这一段上，不是把运动都挤到最后一段
        const Run walked = run(60, 1.0, keys::kW);
        const std::array<glm::dmat4, cam::kSlots> wide = walked.camera.windowPoses(
            kStartNs - 10 * kNsPerSecond, walked.endNs);
        double sum = 0.0;
        for (const glm::dmat4& pose : wide) {
            const glm::dvec3 translation(pose[3]);
            CHECK(translation.z > 0.3 && near(translation.x, 0.0) && near(translation.y, 0.0),
                  "窗口比历史长：每一段都有自己的那部分前进");
            sum += translation.z;
        }
        CHECK(near(sum, walked.camera.position().z, 1e-9), "四段加起来等于走过的路");

        CHECK(isIdentity(product(walked.camera.windowPoses(walked.endNs, walked.endNs))),
              "窗口的起点不早于终点：4 个单位矩阵");
        CHECK(isIdentity(product(walked.camera.windowPoses(walked.endNs + 1, walked.endNs))),
              "窗口的起点晚于终点：4 个单位矩阵");
        cam::ClientCamera fresh;
        CHECK(fresh.historyStartNs() == 0 && isIdentity(fresh.pose()), "还没开始的相机：位姿是单位矩阵，没有历史");
        CHECK(isIdentity(product(fresh.windowPoses(0, kStartNs))), "还没开始的相机：窗口是 4 个单位矩阵");
        CHECK(fresh.historyStartNs() == 0 && isIdentity(fresh.pose()), "问过窗口以后还是没有历史");
        fresh.update(kStartNs, keys::kW, 0.0f, 0.0f);
        CHECK(fresh.historyStartNs() == kStartNs && isIdentity(fresh.pose()), "第一拍只记起点，这一拍的输入不用");

        // 转得太快：每个位姿被限到 11.25°
        cam::Config fast;
        fast.maxDegPerSecond = 360.0;
        fast.keyDegPerSecond = 360.0;
        const Run spun = run(60, 0.75, keys::kRight, 0.0f, 0.0f, fast);
        // 360°/秒下，一拍差的 0.67 纳秒累积起来是万分之一度，容差比 kLoose 放大十倍
        CHECK(near(spun.camera.look().yawDeg, -90.0, 1e-4), "每秒 360°，0.75 秒转了 270°");
        const std::array<glm::dmat4, cam::kSlots> clipped = spun.camera.windowPoses(kStartNs, spun.endNs);
        for (const glm::dmat4& pose : clipped) {
            CHECK(near(cam::rotationBetweenDeg(glm::dmat4(1.0), pose), 11.25, 1e-9),
                  "转得太快：每个位姿被限到 11.25°");
        }
        CHECK(near(cam::rotationBetweenDeg(glm::dmat4(1.0), product(clipped)), 45.0, 1e-9),
              "限过以后四个加起来是 45°，不是 270°");

        // 平移太大：每拍的平移本身已经限过模长，所以取一段比 0.25 秒长的窗口，一个位姿里的平移超过 1
        cam::Config big;
        big.walkScale = 8.0;
        const Run rushed = run(60, 2.0, keys::kW, 0.0f, 0.0f, big);
        // 每拍的平移模长最多是 1，也就是每秒 4 个单位：两秒最多走 8，不是 8 × 4 那么多
        CHECK(rushed.camera.position().z > 7.8 && rushed.camera.position().z <= 8.0 + 1e-9,
              "每拍的平移模长最多是 1");
        CHECK(near(rushed.camera.axes().forward, 8.0), "axes() 报的是弹簧的值，不受这个限制");
        for (const glm::dmat4& pose : rushed.camera.windowPoses(kStartNs, rushed.endNs)) {
            CHECK(near(glm::length(glm::dvec3(pose[3])), 1.0, 1e-9), "平移太大：模长被限到 1");
        }

        // boundPose：只缩平移，不动旋转
        glm::dmat4 far = cam::deltaFromAxes(cam::Axes{ .forward = 1.0 }, 0.25);
        far[3] = glm::dvec4(0.0, 0.0, 5.0, 1.0);
        const glm::dmat4 bounded = cam::boundPose(far);
        CHECK(near(bounded[3].z, 1.0), "boundPose 把平移缩到模长 1");
        EXPECT_SAME(bounded, cam::deltaFromAxes(cam::Axes{ .forward = 1.0 }, 0.25), 1e-12, "旋转不变");
        // boundPose：只缩旋转，平移留着
        glm::dmat4 quarter = cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 1.0);      // Ry(45°)
        quarter[3] = glm::dvec4(0.0, 0.0, 0.5, 1.0);
        glm::dmat4 wantQuarter = cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 0.25);  // Ry(11.25°)
        wantQuarter[3] = glm::dvec4(0.0, 0.0, 0.5, 1.0);
        EXPECT_SAME(cam::boundPose(quarter), wantQuarter, 1e-12, "boundPose 把 45° 缩到 11.25°，平移不变");
        // 反着转 350° 和顺着转 10° 是同一个旋转，矩阵分不出来；按 10° 算，不超界
        glm::dmat4 longWay = cam::deltaFromAxes(cam::Axes{ .yaw = -1.0 }, 350.0 / 45.0);
        EXPECT_SAME(cam::boundPose(longWay), cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 10.0 / 45.0), 1e-9,
                    "boundPose 按矩阵实际代表的那一边算转角");
        CHECK(isIdentity(cam::boundPose(glm::dmat4(1.0))), "单位矩阵不变");

        // reset：回到锚点，历史从这一刻重新开始
        cam::ClientCamera re = walked.camera;
        const int64_t tReset = walked.endNs;
        re.reset(tReset);
        CHECK(isIdentity(re.pose()) && re.look().yawDeg == 0.0 && re.look().pitchDeg == 0.0,
                "reset 之后位姿是单位矩阵");
        CHECK(re.historyStartNs() == tReset, "reset 之后历史从这一刻重新开始");
        CHECK(isIdentity(product(re.windowPoses(tReset - kNsPerSecond, tReset))),
              "reset 之后，之前那一秒的窗口是 4 个单位矩阵");
        CHECK(near(re.axes().forward, 0.0), "reset 之后弹簧也归零");
        int64_t t2 = tReset;
        for (int i = 0; i < 30; ++i) {
            t2 += kTickNs;
            re.update(t2, keys::kW, 0.0f, 0.0f);
        }
        EXPECT_SAME(product(re.windowPoses(tReset, t2)), re.pose(), 1e-9, "reset 之后的窗口从锚点算起");
        CHECK(re.pose()[3].z > 0.5, "reset 以后再按 W 照样往前走");

        // 历史只留 8 秒：更早的样本被裁掉，之后的窗口照常能算
        const Run longWalk = run(60, 12.0, keys::kW);
        CHECK(longWalk.camera.historyStartNs() >= longWalk.endNs - 8 * kNsPerSecond &&
              longWalk.camera.historyStartNs() < longWalk.endNs - 8 * kNsPerSecond + kTickNs,
              "走了 12 秒，历史里最早的样本在 8 秒前");
        const glm::dmat4 lastSecond = product(longWalk.camera.windowPoses(longWalk.endNs - kNsPerSecond,
                                                                          longWalk.endNs));
        CHECK(near(lastSecond[3].z, 2.0, 1e-6) && near(lastSecond[3].x, 0.0) && near(lastSecond[3].y, 0.0) &&
              near(cam::rotationBetweenDeg(glm::dmat4(1.0), lastSecond), 0.0),
              "稳态下最后 1 秒的窗口是沿 +z 走 2 个单位");
        const glm::dmat4 beforeHistory = product(longWalk.camera.windowPoses(kStartNs, longWalk.endNs));
        CHECK(near(beforeHistory[3].z, 4.0, 1e-6),
              "窗口比历史长：每段平移被限到 1，8 秒的四等分是 4 段，乘起来是 4 个单位");

        // 外部驱动（C17 的追尾相机走 drive）：位姿由外面给，历史、窗口和 reset 都和步行的相机同一条路
        cam::ClientCamera driven;
        int64_t tDrive = kStartNs;
        driven.drive(tDrive, glm::dmat4(1.0));
        CHECK(isIdentity(driven.pose()) && driven.historyStartNs() == kStartNs, "drive：第一拍只记起点");
        const int64_t tDrive0 = tDrive;
        for (int i = 0; i < 60; ++i) {
            tDrive += kTickNs;
            driven.drive(tDrive, cam::deltaFromAxes(cam::Axes{ .forward = 1.0, .yaw = 1.0 }, (i + 1) / 60.0));
        }
        const glm::dmat4 flown = cam::deltaFromAxes(cam::Axes{ .forward = 1.0, .yaw = 1.0 }, 1.0);
        EXPECT_SAME(driven.pose(), flown, 1e-9, "drive：位姿就是外面给的那个");
        EXPECT_SAME(product(driven.windowPoses(tDrive0, tDrive)), flown, 1e-9, "drive：窗口的乘积是首尾的相对变换");
        CHECK(near(driven.look().yawDeg, 45.0, 1e-9) && near(driven.look().pitchDeg, 0.0, 1e-9),
              "drive：朝向拆成 yaw、pitch");
        CHECK(near(driven.axes().forward, 0.0) && near(driven.axes().yaw, 0.0) && near(driven.axes().strafe, 0.0),
              "drive：axes() 报零");
        for (const glm::dmat4& pose : driven.windowPoses(tDrive0, tDrive)) {
            CHECK(glm::length(glm::dvec3(pose[3])) <= 1.0 + 1e-12 && cam::rotationDeg(glm::dmat3(pose)) <= cam::kSlotMaxDeg + 1e-9,
                  "drive：窗口里的每一段都被 limit 在引擎的界内");
        }
        driven.reset(tDrive);
        driven.drive(tDrive + kTickNs, glm::dmat4(1.0));
        CHECK(isIdentity(driven.pose()) && driven.historyStartNs() == tDrive, "drive：reset 以后从单位矩阵接着走");
    }

    // ---- 5. 引擎相机的记录 ----
    {
        CHECK(cam::slotOfFrame(0, true) == 0, "一轮的第一个 chunk：锚点那个隐帧只解出第 0 帧");
        CHECK(cam::slotOfFrame(1, true) == 1 && cam::slotOfFrame(4, true) == 1, "第一个 chunk 的第 1 到 4 帧是第 1 个隐帧");
        CHECK(cam::slotOfFrame(5, true) == 2 && cam::slotOfFrame(12, true) == 3 && cam::slotOfFrame(13, true) == -1,
              "第一个 chunk 的第 5 到 12 帧是第 2、3 个隐帧，只有 13 帧");
        CHECK(cam::slotOfFrame(0, false) == 0 && cam::slotOfFrame(3, false) == 0 && cam::slotOfFrame(4, false) == 1 &&
              cam::slotOfFrame(15, false) == 3 && cam::slotOfFrame(16, false) == -1,
              "其余的 chunk：4 帧一个隐帧，16 帧");

        // 测试里的 ACK：4 个位姿，或者不带（没有回显）
        const auto ack = [](uint32_t chunk, uint8_t flags, const std::vector<glm::dmat4>& poses) {
            wire::Ack a;
            a.chunk = chunk;
            a.flags = flags;
            if (!poses.empty()) {
                check(poses.size() == static_cast<size_t>(cam::kSlots), "测试里每个 ACK 带 4 个位姿", __LINE__);
                for (const glm::dmat4& pose : poses) {
                    float flat[16];
                    cam::toRowMajor(pose, flat);
                    a.poses.insert(a.poses.end(), flat, flat + 16);
                }
            }
            return a;
        };
        const glm::dmat4 eye(1.0);
        const glm::dmat4 step = cam::deltaFromAxes(cam::Axes{ .forward = 0.5 }, 0.25);   // 沿 +z 走 0.5
        const glm::dmat4 yaw = cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 0.25);        // 右转 11.25°

        cam::EngineTrack track;
        CHECK(!track.poseOf(0, 0).has_value() && !track.rolloutOf(0).has_value(), "还没收到 ACK：位姿未知");

        track.applyAck(ack(0, wire::ack::kFirst, { eye, eye, eye, eye }));      // 一轮的第一个 chunk
        for (int idx = 0; idx <= 12; ++idx) {
            CHECK(isIdentity(*track.poseOf(0, static_cast<uint16_t>(idx))), "第一个 chunk 的 13 帧都是锚点的位姿");
        }
        CHECK(!track.poseOf(0, 13).has_value(), "第一个 chunk 只有 13 帧");
        CHECK(track.rollouts() == 1 && track.rolloutOf(0) == 0, "第一轮从 0 数");

        track.applyAck(ack(1, 0, { step, yaw, step, eye }));
        // 回显的位姿是 float32，和 double 的乘积差在 1e-7 上下
        EXPECT_SAME(*track.poseOf(1, 0), step, 1e-6, "第 0 个隐帧之后：走了一步");
        EXPECT_SAME(*track.poseOf(1, 3), step, 1e-6, "同一个隐帧解出的 4 帧位姿相同");
        EXPECT_SAME(*track.poseOf(1, 4), step * yaw, 1e-6, "第 1 个隐帧之后：再右转 11.25°");
        EXPECT_SAME(*track.poseOf(1, 8), step * yaw * step, 1e-6, "第 2 个隐帧之后：再走一步");
        EXPECT_SAME(*track.poseOf(1, 15), step * yaw * step, 1e-6, "chunk 的最后一帧");
        CHECK(!track.poseOf(1, 16).has_value(), "chunk 只有 16 帧");
        CHECK(track.rolloutOf(1) == 0 && track.rollouts() == 1, "还是同一轮");
        CHECK(near(cam::lookOf(*track.poseOf(1, 15)).yawDeg, 11.25, 1e-5), "末帧的朝向是右转了 11.25°");
        CHECK(near((*track.poseOf(1, 15))[3].z, 0.5 + 0.5 * kC, 1e-6) && near((*track.poseOf(1, 15))[3].x, 0.5 * kS, 1e-6),
              "末帧的位置：走了两步，第二步是转了以后走的");

        track.applyAck(ack(2, wire::ack::kReset, {}));                          // R 中止了它：没有帧
        CHECK(!track.poseOf(2, 0).has_value() && track.rollouts() == 1, "重开中止的 chunk 不算一轮，也没有位姿");
        track.applyAck(ack(3, wire::ack::kReset | wire::ack::kFirst, { eye, eye, eye, eye }));
        CHECK(track.rollouts() == 2 && track.rolloutOf(3) == 1, "下一个 chunk 是新一轮的第一个");
        CHECK(isIdentity(*track.poseOf(3, 5)), "新一轮从单位矩阵重新开始");
        track.applyAck(ack(4, 0, { yaw, eye, eye, eye }));
        EXPECT_SAME(*track.poseOf(4, 0), yaw, 1e-6, "新一轮的第二个 chunk 在单位矩阵上累乘，不接上一轮的末尾");
        CHECK(track.rolloutOf(4) == 1, "新一轮的第二个 chunk 还在第 1 轮");
        CHECK(!track.poseOf(99, 0).has_value(), "没见过的 chunk：位姿未知");

        // 没带回显的 chunk：连上来时一轮已经开始了，基准未知；中间断一次，后面就不知道了
        cam::EngineTrack blind;
        blind.applyAck(ack(6, 0, { step, step, step, step }));
        CHECK(!blind.poseOf(6, 0).has_value() && blind.rollouts() == 0, "连上来时一轮已经开始了：基准未知");
        blind.applyAck(ack(0, wire::ack::kFirst, { eye, eye, eye, eye }));
        CHECK(isIdentity(*blind.poseOf(0, 3)) && blind.rollouts() == 1, "一轮的第一个 chunk 带回显：又知道了");
        blind.applyAck(ack(1, 0, {}));
        CHECK(!blind.poseOf(1, 0).has_value(), "这个 chunk 没带回显");
        blind.applyAck(ack(2, 0, { step, step, step, step }));
        CHECK(!blind.poseOf(2, 0).has_value(), "中间断了一次，后面的 chunk 位置就不知道了");
        blind.applyAck(ack(3, wire::ack::kFirst, { eye, eye, eye, eye }));
        CHECK(isIdentity(*blind.poseOf(3, 0)) && blind.rolloutOf(3) == 1, "下一轮从头开始，就又知道了");

        cam::EngineTrack old;
        old.applyAck(ack(9, wire::ack::kFirst, { eye, eye, eye, eye }));
        for (uint32_t chunk = 10; chunk < 130; ++chunk) {
            old.applyAck(ack(chunk, 0, { step, step, step, step }));
        }
        CHECK(!old.poseOf(10, 0).has_value(), "太早的 chunk 被清掉了");
        CHECK(old.poseOf(129, 0).has_value(), "最近的还在");

        // 相机的基准。一轮的第一个 chunk 的 ACK 比画面回到首帧早一秒多，这期间上屏的还是上一轮的帧，
        // 所以相机归零时要记下归零前的位姿。
        cam::EngineTrack t2;
        cam::ClientCamera camera;
        int64_t t = kStartNs;
        camera.update(t, 0, 0, 0);
        CHECK(camera.rollout() == 0, "相机一开始在第 0 轮的基准里");
        t2.applyAck(ack(0, wire::ack::kFirst, { eye, eye, eye, eye }));
        const glm::dmat4 left = cam::deltaFromAxes(cam::Axes{ .yaw = -1.0 }, 0.25);      // 左转 11.25°
        for (uint32_t c = 1; c <= 2; ++c) {          // 右转两秒，90°：引擎的每个 chunk 拿到 45°
            for (int i = 0; i < 60; ++i) {
                t += kTickNs;
                camera.update(t, keys::kRight, 0.0f, 0.0f);
            }
            t2.applyAck(ack(c, 0, { yaw, yaw, yaw, yaw }));
        }
        CHECK(near(camera.look().yawDeg, 90.0, kLoose), "相机右转了 90°");
        EXPECT_SAME(camera.poseInBase(0), camera.pose(), 1e-12, "就在这一轮的基准里：不用换算");
        const cam::PoseView inSync = cam::poseView(camera, t2, 2, 15);
        CHECK(inSync.frame.has_value() && near(inSync.frame->yawDeg, 90.0, 1e-5),
              "poseView：上一轮的末帧是转了 90° 以后生成的");
        CHECK(near(inSync.deltaDeg, 0.0, 1e-5), "引擎跟上了相机：差 0");
        CHECK(near(inSync.cameraPos.z, 0.0) && near(inSync.framePos.z, 0.0), "只转向不平移");

        camera.reset(t, 1);                         // 新一轮的第一个 chunk 的 ACK 到了
        CHECK(camera.rollout() == 1 && isIdentity(camera.pose()), "相机归零，进了第 1 轮的基准");
        CHECK(near(cam::lookOf(camera.poseInBase(0)).yawDeg, 90.0, kLoose), "换回第 0 轮的基准：还在转向后的地方");
        for (int i = 0; i < 60; ++i) {              // 新一轮里左转 45°
            t += kTickNs;
            camera.update(t, keys::kLeft, 0.0f, 0.0f);
        }
        CHECK(near(camera.look().yawDeg, -45.0, kLoose), "新一轮里转了 45°");
        CHECK(near(cam::lookOf(camera.poseInBase(0)).yawDeg, 45.0, kLoose), "换回第 0 轮：90° 减 45°");
        // 画面还没回到首帧，上屏的是上一轮的末帧（右转了 90°）。视线换回那一轮的基准是 45°，所以差 45°；
        // 不换算的话是 90° 和 −45° 比，差 135°
        const cam::PoseView oldFrame = cam::poseView(camera, t2, 2, 15);
        CHECK(oldFrame.frame.has_value() && near(oldFrame.frame->yawDeg, 90.0, 1e-5) &&
              near(oldFrame.camera.yawDeg, -45.0, kLoose),
              "poseView：帧是上一轮的，相机在新一轮的基准里");
        CHECK(near(oldFrame.deltaDeg, 45.0, 1e-4), "和上一轮的帧比：相机先换回那一轮的基准，差 45°");
        t2.applyAck(ack(3, wire::ack::kFirst, { eye, eye, eye, eye }));
        t2.applyAck(ack(4, 0, { left, left, left, left }));
        const cam::PoseView same = cam::poseView(camera, t2, 4, 15);
        CHECK(same.frame.has_value() && near(same.frame->yawDeg, -45.0, 1e-5) && near(same.deltaDeg, 0.0, 1e-4),
              "同一轮的帧：直接比，差 0");

        camera.reset(t, 2);                         // 又一轮
        for (int i = 0; i < 60; ++i) {              // 在第 2 轮的基准里右转 45°
            t += kTickNs;
            camera.update(t, keys::kRight, 0.0f, 0.0f);
        }
        CHECK(near(camera.look().yawDeg, 45.0, kLoose), "第 2 轮的基准里转了 45°");
        CHECK(near(cam::lookOf(camera.poseInBase(1)).yawDeg, 0.0, kLoose),
              "换回第 1 轮：进这一轮之前是 −45°，加上 45°");
        CHECK(near(cam::lookOf(camera.poseInBase(0)).yawDeg, 90.0, kLoose),
              "连着两轮：每一轮记的位姿把坐标系换回上一轮");
        camera.reset(t, 2);                         // 同一轮里再归零（按 R 以后它的 ACK 才到）：不记新的
        CHECK(isIdentity(camera.pose()) && near(cam::lookOf(camera.poseInBase(1)).yawDeg, -45.0, kLoose) &&
              near(cam::lookOf(camera.poseInBase(0)).yawDeg, 45.0, kLoose),
              "同一轮里再归零不记新的基准：换算只用之前记下的两次");

        cam::ClientCamera fresh;
        fresh.reset(kStartNs, 3);
        CHECK(fresh.rollout() == 3 && isIdentity(fresh.pose()), "还没开始的相机也能直接放进某一轮的基准");
        EXPECT_SAME(fresh.poseInBase(0), fresh.pose(), 1e-12, "没有可记的归零前的位姿：换算等于不换算");
        const cam::PoseView unknown = cam::poseView(fresh, t2, 99, 0);
        CHECK(!unknown.frame.has_value() && unknown.deltaDeg == 0.0, "帧的位姿未知时 poseView 不给差值");
        CHECK(!unknown.frameC2w.has_value() && !unknown.cameraInBase.has_value(), "帧的位姿未知时也不给重投影要的位姿");
    }

    // ---- 5b. 按视频帧插值位姿（C15） ----
    {
        CHECK(cam::frameInSlot(0, true) == 3 && cam::frameInSlot(1, true) == 0 && cam::frameInSlot(4, true) == 3 &&
              cam::frameInSlot(5, true) == 0 && cam::frameInSlot(12, true) == 3 && cam::frameInSlot(13, true) == -1,
              "第一个 chunk：锚点算第 3 张，之后 4 张一组");
        CHECK(cam::frameInSlot(0, false) == 0 && cam::frameInSlot(3, false) == 3 && cam::frameInSlot(15, false) == 3 &&
              cam::frameInSlot(16, false) == -1, "其余的 chunk：帧号除 4 的余数");
        CHECK(cam::kFrameProgress[0] == 0.25 && cam::kFrameProgress[1] == 0.5 && cam::kFrameProgress[2] == 0.75 &&
              cam::kFrameProgress[3] == 1.0, "第 j 张在 (j+1)/4 处");

        const auto sameBits = [](const glm::dmat4& a, const glm::dmat4& b) {
            for (int col = 0; col < 4; ++col) {
                for (int row = 0; row < 4; ++row) {
                    if (a[col][row] != b[col][row]) {
                        return false;
                    }
                }
            }
            return true;
        };
        const glm::dmat4 a = mat4Of(level(0.0, 0.0), { 1.0, 2.0, 3.0 });
        const glm::dmat4 b = mat4Of(level(15.0, -6.0), { 5.0, 2.0, -1.0 });
        CHECK(sameBits(cam::blendPoses(a, b, 0.0), a) && sameBits(cam::blendPoses(a, b, -0.5), a),
              "blendPoses：t 是 0 给回 a 自己，逐位相同");
        CHECK(sameBits(cam::blendPoses(a, b, 1.0), b) && sameBits(cam::blendPoses(a, b, 2.0), b),
              "blendPoses：t 是 1 给回 b 自己，逐位相同");
        const glm::dmat4 half = cam::blendPoses(a, b, 0.5);
        const double totalDeg = cam::rotationBetweenDeg(a, b);
        CHECK(near(cam::rotationBetweenDeg(a, half), totalDeg * 0.5, 1e-11) &&
              near(cam::rotationBetweenDeg(half, b), totalDeg * 0.5, 1e-11),
              "blendPoses：四元数 slerp 在 SO(3) 上按 t 走恰好一半角度");
        CHECK(near(cam::lookOf(cam::blendPoses(a, mat4Of(level(15.0, 0.0)), 0.5)).yawDeg, 7.5, 1e-12) &&
              near(cam::lookOf(cam::blendPoses(a, mat4Of(level(0.0, -6.0)), 0.5)).pitchDeg, -3.0, 1e-12),
              "blendPoses：单轴偏航与单轴俯仰各取精确一半");
        CHECK(near(half[3].x, 3.0, 1e-12) && near(half[3].y, 2.0, 1e-12) && near(half[3].z, 1.0, 1e-12),
              "blendPoses：位置按 t 线性");
        const glm::dmat4 east = mat4Of(level(179.0, 0.0));
        const glm::dmat4 west = mat4Of(level(-179.0, 0.0));
        CHECK(near(cam::lookOf(cam::blendPoses(east, west, 0.25)).yawDeg, 179.5, 1e-9) &&
              near(std::abs(cam::lookOf(cam::blendPoses(east, west, 0.5)).yawDeg), 180.0, 1e-9),
              "blendPoses：偏航绕过 ±180° 时走短的那一边（179° 到 −179° 是 2°，不是 358°）");
        // 带滚转的位姿（例如引擎俯仰转向累积的滚转）：t=0.25/0.5/0.75/1.0 之间不能丢滚转跳变
        const glm::dmat4 rolled = mat4Of(level(-70.0, -40.0)) * cam::deltaFromAxes(cam::Axes{ .roll = 1.0 }, 20.0 / 45.0);
        for (const double frac : cam::kFrameProgress) {
            CHECK(near(cam::rotationBetweenDeg(rolled, cam::blendPoses(rolled, rolled, frac)), 0.0, 1e-11),
                  "blendPoses：两端相同且带 20° 滚转时，4 张视频帧差角全是 0（无 4 Hz 跳变）");
        }
        const glm::dmat4 rolledNext = rolled * cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 0.25);
        for (size_t j = 0; j < cam::kFrameProgress.size(); ++j) {
            const glm::dmat4 p = cam::blendPoses(rolled, rolledNext, cam::kFrameProgress[j]);
            CHECK(near(cam::rotationBetweenDeg(rolled, p), 11.25 * cam::kFrameProgress[j], 1e-10),
                  "blendPoses：带滚转转向时 4 张视频帧按 (j+1)/4 均匀过渡");
        }
        // 匀速斜着转半秒：slerp 中点和零滚转路径的朝向很接近（差异在几何测地线与欧拉路径之差以内）
        cam::ClientCamera turner;
        int64_t tTurn = kStartNs;
        turner.update(tTurn, 0, 0.0f, 0.0f);
        const glm::dmat4 start = turner.pose();
        for (int i = 0; i < 15; ++i) {
            tTurn += kTickNs;
            turner.update(tTurn, keys::kRight | keys::kUp, 0.0f, 0.0f);
        }
        const glm::dmat4 quarter = turner.pose();
        for (int i = 0; i < 15; ++i) {
            tTurn += kTickNs;
            turner.update(tTurn, keys::kRight | keys::kUp, 0.0f, 0.0f);
        }
        const glm::dmat4 end = turner.pose();
        const cam::Look viaBlend = cam::lookOf(cam::blendPoses(start, end, 0.5));
        const cam::Look walked = cam::lookOf(quarter);
        CHECK(cam::lookOf(end).pitchDeg > 5.0 && near(viaBlend.yawDeg, walked.yawDeg, 0.25) &&
              near(viaBlend.pitchDeg, walked.pitchDeg, 0.25),
              "blendPoses：斜着匀速转半秒，中点朝向与相机走到的接近");

        // 和第 5 节同样的 ACK：先走了 0.5，右转 11.25°，再走一步，不动
        const auto ack = [](uint32_t chunk, uint8_t flags, const std::vector<glm::dmat4>& poses) {
            wire::Ack a;
            a.chunk = chunk;
            a.flags = flags;
            if (!poses.empty()) {
                check(poses.size() == static_cast<size_t>(cam::kSlots), "测试里每个 ACK 带 4 个位姿", __LINE__);
                for (const glm::dmat4& pose : poses) {
                    float flat[16];
                    cam::toRowMajor(pose, flat);
                    a.poses.insert(a.poses.end(), flat, flat + 16);
                }
            }
            return a;
        };
        const glm::dmat4 eye(1.0);
        const glm::dmat4 step = cam::deltaFromAxes(cam::Axes{ .forward = 0.5 }, 0.25);   // 沿 +z 走 0.5
        const glm::dmat4 yaw = cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 0.25);        // 右转 11.25°
        cam::EngineTrack lerp;
        CHECK(lerp.frameLerp(), "按视频帧插值默认开着");
        lerp.applyAck(ack(0, wire::ack::kFirst, { eye, eye, eye, eye }));
        lerp.applyAck(ack(1, 0, { step, yaw, step, eye }));
        for (int idx = 0; idx <= 12; ++idx) {
            CHECK(isIdentity(*lerp.poseOfFrame(0, static_cast<uint16_t>(idx))), "第一个 chunk 的 13 帧都还是锚点的位姿");
        }
        for (int j = 0; j < 4; ++j) {
            const glm::dmat4 p = *lerp.poseOfFrame(1, static_cast<uint16_t>(j));
            EXPECT_SAME(p, mat4Of(level(0.0, 0.0), { 0.0, 0.0, 0.5 * (j + 1) / 4 }), 1e-6,
                        "第 0 个隐帧：只走路，朝向不变，位置走到 (j+1)/4");
        }
        for (int j = 0; j < 4; ++j) {
            const glm::dmat4 p = *lerp.poseOfFrame(1, static_cast<uint16_t>(4 + j));
            EXPECT_SAME(p, mat4Of(level(11.25 * (j + 1) / 4, 0.0), { 0.0, 0.0, 0.5 }), 1e-6,
                        "第 1 个隐帧：朝向从 0 转到 11.25°，第 j 张在 (j+1)/4；位置不动");
        }
        for (int j = 0; j < 4; ++j) {
            const glm::dmat4 p = *lerp.poseOfFrame(1, static_cast<uint16_t>(8 + j));
            EXPECT_SAME(p, mat4Of(level(11.25, 0.0), { 0.5 * kS * (j + 1) / 4, 0.0, 0.5 + 0.5 * kC * (j + 1) / 4 }), 1e-6,
                        "第 2 个隐帧：朝向不变，沿转了以后的方向走一步，位置按 (j+1)/4");
        }
        EXPECT_SAME(*lerp.poseOfFrame(1, 12), step * yaw * step, 1e-6, "位姿不变的隐帧：4 张都是同一个位姿");
        EXPECT_SAME(*lerp.poseOfFrame(1, 15), step * yaw * step, 1e-6, "位姿不变的隐帧：最后一张");
        // 一组的最后一张就是隐帧自己的位姿，逐位相同；隐帧自己的位姿（poseOf）没有变
        for (int idx = 0; idx < 16; ++idx) {
            if (idx % 4 == 3) {
                CHECK(sameBits(*lerp.poseOfFrame(1, static_cast<uint16_t>(idx)), *lerp.poseOf(1, static_cast<uint16_t>(idx))),
                      "每组的第 3 张就是隐帧自己的位姿");
            }
        }
        EXPECT_SAME(*lerp.poseOf(1, 0), step, 1e-6, "poseOf 还是隐帧自己的位姿：第 0 个");
        EXPECT_SAME(*lerp.poseOf(1, 7), step * yaw, 1e-6, "poseOf 还是隐帧自己的位姿：第 1 个");
        // 跨 chunk：下一个 chunk 的第 0 个隐帧从上一个 chunk 的末尾出发
        lerp.applyAck(ack(2, 0, { yaw, eye, eye, eye }));
        for (int j = 0; j < 4; ++j) {
            const glm::dmat4 p = *lerp.poseOfFrame(2, static_cast<uint16_t>(j));
            EXPECT_SAME(p, mat4Of(level(11.25 + 11.25 * (j + 1) / 4, 0.0), { 0.5 * kS, 0.0, 0.5 + 0.5 * kC }), 1e-6,
                        "第 2 个 chunk 的第 0 个隐帧：接着上一个 chunk 的末尾转；位置不动");
        }
        // 关掉插值：每张都是隐帧自己的位姿，逐位相同
        lerp.setFrameLerp(false);
        CHECK(!lerp.frameLerp(), "关掉了");
        for (uint32_t chunk = 0; chunk <= 2; ++chunk) {
            for (int idx = 0; idx < (chunk == 0 ? 13 : 16); ++idx) {
                CHECK(sameBits(*lerp.poseOfFrame(chunk, static_cast<uint16_t>(idx)), *lerp.poseOf(chunk, static_cast<uint16_t>(idx))),
                      "--no-pose-lerp：按视频帧的位姿就是隐帧自己的位姿，逐位相同");
            }
        }
        CHECK(!lerp.poseOfFrame(99, 0).has_value() && !lerp.poseOfFrame(1, 16).has_value() &&
              !lerp.poseOfFrame(0, 13).has_value(), "没见过的 chunk、超出这个 chunk 的帧：位姿未知");
        lerp.setFrameLerp(true);

        // poseView：帧的朝向是插值以后的，latent 是隐帧自己的，frameProgress 是这一张在组里的位置
        cam::ClientCamera still;
        still.update(kStartNs, 0, 0.0f, 0.0f);
        const cam::PoseView mid = cam::poseView(still, lerp, 1, 5);        // 第 1 个隐帧的第 1 张
        CHECK(mid.frame.has_value() && mid.latent.has_value() && near(mid.frame->yawDeg, 5.625, 1e-6) &&
              near(mid.latent->yawDeg, 11.25, 1e-6) && near(mid.frameProgress, 0.5, 0.0),
              "poseView：帧在走到一半的地方，隐帧自己的位姿是转完的");
        CHECK(near(mid.deltaDeg, 5.625, 1e-6), "poseView：差角按视频帧的位姿算");
        double progress = 0.0;
        const glm::dmat4 third = *lerp.poseOfFrame(2, 2, &progress);
        CHECK(near(progress, 0.75, 0.0) && near(cam::lookOf(third).yawDeg, 11.25 + 11.25 * 0.75, 1e-6),
              "poseOfFrame 把这一张在组里的位置带出来");
        lerp.setFrameLerp(false);
        const cam::PoseView flat = cam::poseView(still, lerp, 1, 5);
        CHECK(flat.frame.has_value() && flat.latent.has_value() && near(flat.frame->yawDeg, flat.latent->yawDeg, 0.0) &&
              flat.frameProgress == 1.0 && near(flat.deltaDeg, 11.25, 1e-6),
              "poseView：关着插值时帧的朝向就是隐帧自己的，frameProgress 是 1");

        // ---- 5c. 闭环追赶（2026-12-14 manual_wall_1 暴露的开环漂移与俯仰滚转累积） ----
        {
            cam::EngineTrack clTrack;
            CHECK(!clTrack.latestPose(0).has_value(), "收到 FIRST 之前 latestPose 为空");
            clTrack.applyAck(ack(0, wire::ack::kFirst, { eye, eye, eye, eye }));
            CHECK(clTrack.latestPose(0).has_value() && isIdentity(*clTrack.latestPose(0)),
                  "收到 FIRST 后 latestPose 是单位阵");
            CHECK(!clTrack.latestPose(1).has_value(), "轮次对不上时 latestPose 为空");

            // 模拟 manual_wall_1 的最坏工况：先仰到 +45°，再以每 chunk 1.12 秒（超过 1 秒，
            // 使每个隐帧都被 boundPose 限幅到 11.25°）连续满速偏航 5 个 chunk，然后停手 2 个 chunk。
            cam::ClientCamera clCam;
            int64_t tCl = kStartNs;
            clCam.update(tCl, 0, 0.0f, 0.0f);
            int64_t applied = tCl;
            uint32_t chunk = 1;
            const auto sendChunk = [&](int ticks, uint16_t held) {
                for (int i = 0; i < ticks; ++i) {
                    tCl += kTickNs;
                    clCam.update(tCl, held, 0.0f, 0.0f);
                }
                const auto poses = clCam.windowPoses(applied, tCl, clTrack.latestPose(clCam.rollout()));
                std::vector<glm::dmat4> echoed(poses.begin(), poses.end());
                clTrack.applyAck(ack(chunk++, 0, echoed));
                applied = tCl;
            };
            sendChunk(66, keys::kUp);                   // 1.1 s：俯仰到 +45°
            for (int c = 0; c < 5; ++c) {
                sendChunk(67, keys::kRight | keys::kW); // 1.12 s 满速右转+前进：每次都会触发 11.25° 限幅
            }
            // 停手两个 chunk：引擎位姿应完全追上客户端，无永久俯仰越界、无残余滚转、无 4 Hz 跳变
            sendChunk(60, 0);
            sendChunk(60, 0);
            const uint32_t lastChunk = chunk - 1;
            const glm::dmat4 endEngine = *clTrack.latestPose(clCam.rollout());
            CHECK(cam::rotationBetweenDeg(endEngine, clCam.pose()) < 1e-4,
                  "闭环追赶：俯仰 45° 超限连转停手后，引擎朝向完全收敛到客户端（差角 < 1e-4°）");
            CHECK(glm::length(glm::dvec3(endEngine[3]) - clCam.position()) < 1e-4,
                  "闭环追赶：停手后位置也完全收敛（无残差漂移）");
            CHECK(near(cam::lookOf(endEngine).pitchDeg, 45.0, 1e-4),
                  "闭环追赶：引擎俯仰准确停在 45°（不再漂到 55°）");
            // 末尾静止 chunk 的 4 张视频帧（t=0.25/0.5/0.75/1.0）差角全都接近 0，没有 4 Hz 跳变
            for (uint16_t idx = 12; idx < 16; ++idx) {
                const cam::PoseView pv = cam::poseView(clCam, clTrack, lastChunk, idx);
                CHECK(pv.frame.has_value() && pv.deltaDeg < 1e-4,
                      "闭环追赶后静止帧的 4 张视频帧差角全部 < 1e-4°（无 4 Hz 滚转跳变）");
            }
            // 按 R 切到下一轮后，在新的 FIRST ACK 到达前 latestPose 返回空，不会误用上一轮位姿
            clCam.reset(tCl, clTrack.rollouts());
            CHECK(!clTrack.latestPose(clCam.rollout()).has_value(),
                  "R 切轮次后，新 FIRST 到达前 latestPose 为空");
        }
    }

    // ---- 6. 重投影 ----
    {
        const cam::Intrinsics k = cam::kLakeIntrinsics;
        const cam::Intrinsics file{ 415.529785f, 415.6922f * 464.0 / 480.0, 415.777863f, 239.777786f * 464.0 / 480.0 };
        CHECK(near(k.fx, file.fx, 1e-9) && near(k.fy, file.fy, 1e-9) && near(k.cx, file.cx, 1e-9) &&
              near(k.cy, file.cy, 1e-9),
              "lake 的内参是上游 examples/03 的那四个数，fy、cy 乘了 464/480");
        CHECK(near(2.0 * glm::degrees(std::atan(416.0 / k.fx)), 90.0, 0.1) &&
              near(2.0 * glm::degrees(std::atan(232.0 / k.fy)), 60.0, 0.01),
              "换算以后是水平 90°、竖直 60° 的针孔相机");
        const cam::Intrinsics half = cam::scaledTo(k, 416u, 232u);
        CHECK(near(half.fx, k.fx / 2.0, 1e-9) && near(half.fy, k.fy / 2.0, 1e-9) &&
              near(half.cx, k.cx / 2.0, 1e-9) && near(half.cy, k.cy / 2.0, 1e-9),
              "scaledTo：帧缩到一半，内参跟着缩到一半");

        const glm::dmat4 eye(1.0);
        const glm::dvec2 centre(k.cx, k.cy);         // 连续坐标 (cx, cy) 正对光轴
        const cam::ReprojectConfig free{ .maxDeg = 180.0 };
        CHECK(!cam::reproject(eye, eye).has_value(), "两个位姿一样：不用重投影");
        CHECK(!cam::reproject(eye, mat4Of(level(0.005, 0.0))).has_value(), "差角不到 0.01°：不重投影");
        CHECK(cam::reproject(eye, mat4Of(level(0.02, 0.0))).has_value(), "差角过了 0.01°：重投影");

        // 帧是按锚点生成的，玩家向右转了 θ：画面中心看到的是原来右边 fx·tan θ 处的东西，原画面向左移
        for (const double theta : { 1.0, 10.0, 44.0 }) {
            const cam::Warp w = *cam::reproject(eye, mat4Of(level(theta, 0.0)), free);
            const glm::dvec2 src = *cam::sourcePixel(w, k, centre);
            CHECK(near(src.x, k.cx + k.fx * std::tan(glm::radians(theta)), 1e-9) && near(src.y, k.cy, 1e-9),
                  "向右转 θ：画面中心取自 cx + fx·tan θ");
            CHECK(near(w.askedDeg, theta, 1e-9) && near(w.appliedDeg, theta, 1e-9) && !w.clamped,
                  "没超上限：要转多少就用多少");
        }
        // 反过来：帧生成时相机已经在右边（玩家后来左转了 θ），画面中心取自左边
        {
            const cam::Warp w = *cam::reproject(mat4Of(level(10.0, 0.0)), eye, free);
            const glm::dvec2 src = *cam::sourcePixel(w, k, centre);
            CHECK(near(src.x, k.cx - k.fx * std::tan(glm::radians(10.0)), 1e-9), "帧在右边：画面中心取自 cx − fx·tan θ");
        }
        // 向下看 φ：画面中心取自下面，原画面向上移；反过来取自上面
        {
            const glm::dvec2 down = *cam::sourcePixel(*cam::reproject(eye, mat4Of(level(0.0, 20.0)), free), k, centre);
            CHECK(near(down.x, k.cx, 1e-9) && near(down.y, k.cy + k.fy * std::tan(glm::radians(20.0)), 1e-9),
                  "向下看 φ：画面中心取自 cy + fy·tan φ");
            const glm::dvec2 up = *cam::sourcePixel(*cam::reproject(mat4Of(level(0.0, 20.0)), eye, free), k, centre);
            CHECK(near(up.x, k.cx, 1e-9) && near(up.y, k.cy - k.fy * std::tan(glm::radians(20.0)), 1e-9),
                  "帧在下面：画面中心取自 cy − fy·tan φ");
        }

        // 偏心的像素、又转又俯仰：输出像素的射线转到帧相机里，和 sourcePixel 给的源像素的射线是同一条。
        // 两个位姿带着不同的平移，平移不参与
        const glm::dmat4 frame = mat4Of(level(20.0, -10.0), { 3.0, -1.0, 2.0 });
        const glm::dmat4 player = mat4Of(level(-35.0, 25.0), { -7.0, 4.0, 0.5 });
        const cam::Warp both = *cam::reproject(frame, player, free);
        CHECK(near(both.askedDeg, cam::rotationBetweenDeg(frame, player), 1e-9), "要转的角度就是两个位姿的转角");
        const glm::dmat3 rFrame(frame);
        const glm::dmat3 rPlayer(player);
        const glm::dvec3 frameForward = rFrame[2];      // 帧相机的 z 轴，向前
        double worst = 1.0;
        int inFront = 0;
        for (const double u : { 60.0, 300.0, k.cx, 540.0, 780.0 }) {
            for (const double v : { 40.0, 150.0, k.cy, 330.0, 430.0 }) {
                const glm::dvec2 out(u, v);
                const glm::dvec3 world = glm::normalize(rPlayer * rayThrough(k, out));
                const std::optional<glm::dvec2> src = cam::sourcePixel(both, k, out);
                if (glm::dot(world, frameForward) <= 0.0) {
                    // 位姿差有六十多度，角落上的像素面朝帧相机的背后
                    CHECK(!src.has_value(), "世界方向不在帧相机的前半面里：没有来源");
                    continue;
                }
                ++inFront;
                CHECK(src.has_value(), "世界方向在帧相机的前半面里：有来源");
                if (!src.has_value()) {
                    continue;
                }
                const glm::dvec3 got = glm::normalize(rFrame * rayThrough(k, *src));
                worst = std::min(worst, glm::dot(world, got));
            }
        }
        CHECK(inFront >= 20, "25 个像素里至少 20 个在帧相机的前半面里，下面的比较才有意义");
        CHECK(worst > 1.0 - 1e-12, "输出像素的射线和源像素的射线是同一个世界方向（最差的一个）");
        const glm::dvec2 moved = *cam::sourcePixel(*cam::reproject(frame, mat4Of(level(-35.0, 25.0), { 90.0, 90.0, 90.0 }), free),
                                                   k, glm::dvec2(300.0, 150.0));
        const glm::dvec2 before = *cam::sourcePixel(both, k, glm::dvec2(300.0, 150.0));
        CHECK(near(moved.x, before.x, 1e-9) && near(moved.y, before.y, 1e-9), "只挪相机的位置，不改变重投影");

        // 帧的位姿在引擎那边是 float32 的相对位姿乘出来的，带着 10⁻⁷ 的噪声。相机停下来以后它和相机的朝向
        // 其实相同（差 10⁻⁷ 度）：转角要量得出来这么小，重投影也要认出“不用转”。2026-12-11 之前用迹算转角，
        // 同样的位姿量出 0.01 度上下，转向结束以后每拍都越过门槛重投影。四段窗口的落点全试一遍。
        {
            constexpr int kSteps = 14;
            std::vector<glm::dmat4> path;
            for (int i = 0; i <= kSteps; ++i) {
                path.push_back(mat4Of(level(-6.0 * i / kSteps, 8.0 * i / kSteps)));
            }
            const glm::dmat4 rest = path.back();
            const double restAngle = cam::rotationBetweenDeg(glm::dmat4(1.0), rest);
            double worstEqual = 0.0;
            double worstAngle = 0.0;
            int patterns = 0;
            int warped = 0;
            for (int a = 1; a < kSteps; ++a) {
                for (int b = a; b < kSteps; ++b) {
                    for (int c = b; c < kSteps; ++c) {
                        // 四段窗口：[0,a]、[a,b]、[b,c]、[c,末尾]，每一段的相对位姿过一遍 float32，再乘回去
                        glm::dmat4 frame(1.0);
                        int start = 0;
                        for (const int end : { a, b, c, kSteps }) {
                            glm::dmat4 relative = glm::inverse(path[static_cast<size_t>(start)]) *
                                                  path[static_cast<size_t>(end)];
                            float flat[16];
                            cam::toRowMajor(relative, flat);          // 协议里带的就是这 16 个 float32
                            for (int col = 0; col < 4; ++col) {
                                for (int row = 0; row < 4; ++row) {
                                    relative[static_cast<size_t>(col)][static_cast<size_t>(row)] = flat[row * 4 + col];
                                }
                            }
                            frame = frame * relative;
                            start = end;
                        }
                        ++patterns;
                        worstEqual = std::max(worstEqual, cam::rotationBetweenDeg(frame, rest));
                        worstAngle = std::max(worstAngle,
                                              std::fabs(cam::rotationBetweenDeg(glm::dmat4(1.0), frame) - restAngle));
                        warped += cam::reproject(frame, rest).has_value() ? 1 : 0;
                    }
                }
            }
            CHECK(patterns > 300, "四段窗口的落点试了三百多种");
            CHECK(worstEqual < 1e-5, "float32 乘出来的帧位姿和相机的朝向相同：转角在 10⁻⁵ 度以内");
            CHECK(worstAngle < 1e-5, "同一个朝向的转角不因为带着 float32 的噪声而变");
            CHECK(warped == 0, "朝向相同就不重投影，不管窗口的落点在哪");
        }

        // 玩家背对着帧的相机：画面中心的射线落在帧相机的背后，没有来源
        const cam::Warp around = *cam::reproject(eye, mat4Of(level(170.0, 0.0)), free);
        CHECK(!cam::sourcePixel(around, k, centre).has_value(), "射线落在帧相机的背后：没有来源");
        // 转了 60°（不钳制）：水平视场是 90°，输出里正左方 45° 的那条射线离帧相机的前方 60° − 45° = 15°，
        // 还在前面；正右方 45° 的是 60° + 45° = 105°，到了背后
        const cam::Warp tight = *cam::reproject(eye, mat4Of(level(60.0, 0.0)), free);
        const glm::dvec2 leftEdge = *cam::sourcePixel(tight, k, glm::dvec2(k.cx - k.fx, k.cy));
        CHECK(near(leftEdge.x, k.cx + k.fx * std::tan(glm::radians(15.0)), 1e-9),
              "转了 60°：左边 45° 处的像素取自帧里离中心 15° 的地方");
        CHECK(!cam::sourcePixel(tight, k, glm::dvec2(k.cx + k.fx, k.cy)).has_value(), "转了 60°：右边 45° 处的射线在背后");

        // 钳制：默认最多转 10°（C16，从 15 压下来的），绕的是同一个轴
        {
            const double cap = cam::ReprojectConfig{}.maxDeg;
            CHECK(near(cap, 10.0, 0.0), "钳制的默认上限是 10°");
            const cam::Warp w = *cam::reproject(eye, mat4Of(level(40.0, 0.0)));
            const glm::dvec2 src = *cam::sourcePixel(w, k, centre);
            CHECK(near(w.askedDeg, 40.0, 1e-9) && near(w.appliedDeg, cap, 1e-9) && w.clamped, "要转 40°：只转了 10°，记下钳制");
            CHECK(near(src.x, k.cx + k.fx * std::tan(glm::radians(cap)), 1e-9) && near(src.y, k.cy, 1e-9),
                  "钳制以后还是绕竖直轴：画面中心取自 cx + fx·tan 10°");
            const glm::dvec2 leftSrc = *cam::sourcePixel(*cam::reproject(eye, mat4Of(level(-40.0, 0.0))), k, centre);
            CHECK(near(leftSrc.x, k.cx - k.fx * std::tan(glm::radians(cap)), 1e-9), "向左也一样，方向不变");
            const glm::dvec2 downSrc = *cam::sourcePixel(*cam::reproject(eye, mat4Of(level(0.0, 40.0))), k, centre);
            CHECK(near(downSrc.x, k.cx, 1e-9) && near(downSrc.y, k.cy + k.fy * std::tan(glm::radians(cap)), 1e-9),
                  "俯仰超限：只转 10°，还是绕相机的横轴");
            // 斜着转：绕原来的轴只转 10°。用四元数独立算一遍
            const glm::dmat4 diagPlayer = mat4Of(level(30.0, 30.0));
            const cam::Warp diag = *cam::reproject(eye, diagPlayer);
            CHECK(diag.clamped && near(diag.appliedDeg, cap, 1e-9), "斜着转 40° 多：钳到 10°");
            const glm::dquat full(glm::inverse(glm::dmat3(eye)) * glm::dmat3(diagPlayer));
            const glm::dmat3 want(glm::angleAxis(glm::radians(cap), glm::axis(full)));
            EXPECT_SAME(glm::dmat4(diag.rotation), glm::dmat4(want), 1e-12, "钳制是绕原来的那个轴转 10°");
            CHECK(cam::reproject(eye, mat4Of(level(9.0, 0.0)))->clamped == false, "没到上限就不钳");
        }

        // 背景此刻对应的相机（无人机按它投影，cam::backgroundCamera）：没重投影就是帧的朝向；重投影了是帧的朝向
        // 右乘实际转过去的旋转；位置都是玩家此刻的
        {
            const glm::dvec3 playerAt(4.0, 2.0, 9.0);
            const glm::dmat4 frame = mat4Of(level(20.0, -5.0), glm::dvec3(3.0, 1.0, 7.0));
            const glm::dmat4 player = mat4Of(level(60.0, -5.0), playerAt);
            EXPECT_SAME(cam::backgroundCamera(frame, std::nullopt, playerAt), mat4Of(level(20.0, -5.0), playerAt), 1e-12,
                        "没重投影：帧的朝向、玩家此刻的位置");
            const cam::Warp clampedWarp = *cam::reproject(frame, player);
            const glm::dmat4 turned = cam::backgroundCamera(frame, clampedWarp, playerAt);
            CHECK(clampedWarp.clamped && near(cam::rotationBetweenDeg(frame, turned), clampedWarp.appliedDeg, 1e-9),
                  "重投影了：从帧的朝向转过去实际转的角度（钳制时只有上限那么多）");
            CHECK(near(cam::rotationBetweenDeg(frame, player) - cam::rotationBetweenDeg(turned, player),
                       clampedWarp.appliedDeg, 1e-9),
                  "转了以后离玩家的朝向近了实际转的那么多");
            CHECK(glm::length(glm::dvec3(turned[3]) - playerAt) < 1e-12, "位置是玩家此刻的，不是帧的");
            EXPECT_SAME(cam::backgroundCamera(player, std::nullopt, playerAt), player, 1e-12,
                        "帧的朝向就是玩家的：背景相机就是玩家的相机");
            // 帧在玩家的后面（平移了）：朝向照旧是帧的，位置换成玩家的
            const glm::dmat4 behind = cam::backgroundCamera(frame, std::nullopt, playerAt);
            CHECK(near(glm::dot(glm::dvec3(behind[2]), glm::normalize(glm::dvec3(frame[2]))), 1.0, 1e-12),
                  "光轴还是帧的光轴");
        }
    }

    if (g_failures == 0) {
        std::printf("[PASS] camera: %d checks\n", g_checks);
    } else {
        std::fprintf(stderr, "[FAIL] camera: %d of %d checks failed\n", g_failures, g_checks);
    }
    return g_failures == 0 ? 0 : 1;
}
