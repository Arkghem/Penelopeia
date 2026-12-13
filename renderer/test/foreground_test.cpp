// foreground_test：前景的信标（C1，render/Foreground.h）的 GPU 测试。离屏，要显卡，走真的 Composer::draw 加读回。
//
// 参考是解析的：fg::project 把信标的八个角投到绘制区域上，取凸包（信标是凸的，整个在相机前面），像素中心
// 落在凸包里的就是信标该盖住的像素。
//
//   1. 轮廓对解析的投影：读回的目标图里信标盖住的像素，和凸包逐像素比，差在边的几个像素以内
//   2. 顶面看得到：从上往下看，正中那个像素是顶面的颜色，不是背景。剔除了背面：朝外的面留下来了，
//      绕反了的话顶面会被剔掉，从上面看进去是空的
//   3. 前后关系：近的信标挡住远的，重叠处是近的颜色，远的只露出没被挡住的那一条
//   4. 半透明：alpha 0.5 的顶面和背景混出来是对的（在线性里混）
//   5. 和重投影后的背景对齐：源帧里按相机 A 画了信标的轮廓，重投影到相机 B 以后，和按相机 B 画的前景
//      重合；按相机 A 的轮廓（没转过去的那个位置）对不上，做对照
//   6. 宽高比不同（1200x928）：信标伸到画面外面去，黑边里一个像素都不画
//   7. 逐拍留图的读回缓冲按帧槽分开（render/BeatDump.h）：两拍同时在飞，各写各的，内容和走截图那条路
//      画出来的一样；截图那份缓冲没被动过
//
// 开验证层：PENELOPEIA_GPU_TEST_VALIDATE=1。
//
// 退出码：0 = 全部通过；非 0 = 失败，失败项打印到 stderr，带行号。

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

#include "RHI/O5MInstance.h"
#include "camera/Camera.h"
#include "camera/Reproject.h"
#include "render/Composer.h"
#include "render/DepthTarget.h"
#include "render/Foreground.h"
#include "render/Screenshot.h"
#include "render/WarpTarget.h"
#include "video/Decoder.h"
#include "video/TextureRing.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::cerr << "[FAIL] line " << line << ": " << msg << "\n";
    }
}
#define CHECK(cond, msg) check((cond), (msg), __LINE__)

constexpr uint32_t kWidth = 832;
constexpr uint32_t kHeight = 464;
constexpr vk::Format kFormat = vk::Format::eB8G8R8A8Srgb;
constexpr uint8_t kBackground = 16;      // 背景是均匀的深灰（sRGB 的码值）
constexpr vk::Extent2D kTarget{ 1664, 928 };          // 2 倍，离屏截图用的尺寸

void waitFence(const vk::raii::Device& device, const vk::Fence& fence) {
    if (device.waitForFences(fence, vk::True, UINT64_MAX) != vk::Result::eSuccess) {
        throw std::runtime_error("等 fence 失败");
    }
}

struct FrameSync {
    vk::raii::CommandBuffer command;
    vk::raii::Fence fence;
};

FrameSync makeFrameSync(const vk::raii::Device& device, const vk::raii::CommandPool& pool) {
    vk::raii::CommandBuffers commands(device, { *pool, vk::CommandBufferLevel::ePrimary, 1 });
    return FrameSync{
        .command = std::move(commands.front()),
        .fence = vk::raii::Fence(device, vk::FenceCreateInfo(vk::FenceCreateFlagBits::eSignaled)),
    };
}

// 线性的 0 到 1 写进 sRGB 的目标图以后的码值，和它的逆
uint8_t srgbByte(double linear) {
    const double c = std::clamp(linear, 0.0, 1.0);
    const double s = c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
    return static_cast<uint8_t>(std::clamp(std::lround(s * 255.0), 0L, 255L));
}
double linearOf(uint8_t srgb) {
    const double s = static_cast<double>(srgb) / 255.0;
    return s <= 0.04045 ? s / 12.92 : std::pow((s + 0.055) / 1.055, 2.4);
}

using Mask = std::vector<uint8_t>;      // 每个像素一个字节，1 是在里面

// 点在不在凸多边形里：各条边的叉积同号（顶点的绕向不限），恰好在边上也算在里面
bool insideHull(const std::vector<glm::dvec2>& hull, const glm::dvec2& p) {
    if (hull.size() < 3) {
        return false;
    }
    int sign = 0;
    for (size_t i = 0; i < hull.size(); ++i) {
        const glm::dvec2& a = hull[i];
        const glm::dvec2& b = hull[(i + 1) % hull.size()];
        const double cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        const int s = cross > 0.0 ? 1 : cross < 0.0 ? -1 : 0;
        if (s != 0) {
            if (sign == 0) {
                sign = s;
            } else if (s != sign) {
                return false;
            }
        }
    }
    return true;
}

// 二维的凸包（monotone chain），逆时针
std::vector<glm::dvec2> convexHull(std::vector<glm::dvec2> points) {
    std::sort(points.begin(), points.end(), [](const glm::dvec2& a, const glm::dvec2& b) {
        return a.x != b.x ? a.x < b.x : a.y < b.y;
    });
    const auto cross = [](const glm::dvec2& o, const glm::dvec2& a, const glm::dvec2& b) {
        return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    };
    std::vector<glm::dvec2> hull(2 * points.size());
    size_t k = 0;
    for (size_t i = 0; i < points.size(); ++i) {
        while (k >= 2 && cross(hull[k - 2], hull[k - 1], points[i]) <= 0.0) {
            --k;
        }
        hull[k++] = points[i];
    }
    for (size_t i = points.size() - 1, t = k + 1; i > 0; --i) {
        while (k >= t && cross(hull[k - 2], hull[k - 1], points[i - 1]) <= 0.0) {
            --k;
        }
        hull[k++] = points[i - 1];
    }
    hull.resize(k - 1);
    return hull;
}

// 信标的轮廓在 width x height 的绘制区域上的凸包（连续的像素坐标）。有一个角在相机背后时是空的
std::vector<glm::dvec2> silhouette(const fg::Camera& camera, const fg::Beacon& beacon,
                                   uint32_t width, uint32_t height) {
    std::vector<glm::dvec2> points;
    for (const glm::dvec3& corner : fg::corners(beacon)) {
        const std::optional<glm::dvec3> p = fg::project(camera, corner, width, height);
        if (!p.has_value()) {
            return {};
        }
        points.emplace_back(p->x, p->y);
    }
    return convexHull(points);
}

Mask hullMask(const std::vector<glm::dvec2>& hull, uint32_t width, uint32_t height) {
    Mask mask(static_cast<size_t>(width) * height, 0);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            mask[static_cast<size_t>(y) * width + x] =
                insideHull(hull, glm::dvec2(static_cast<double>(x) + 0.5, static_cast<double>(y) + 0.5)) ? 1 : 0;
        }
    }
    return mask;
}

size_t count(const Mask& mask) {
    return static_cast<size_t>(std::count(mask.begin(), mask.end(), 1));
}

size_t symDiff(const Mask& a, const Mask& b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        n += a[i] != b[i] ? 1 : 0;
    }
    return n;
}

// 读回的像素（RGBA）里满足条件的那些
Mask maskOf(const std::vector<uint8_t>& pixels, uint32_t width, uint32_t height,
            const std::function<bool(const uint8_t*)>& pred) {
    Mask mask(static_cast<size_t>(width) * height, 0);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const uint8_t* px = &pixels[(static_cast<size_t>(y) * width + x) * 4];
            mask[static_cast<size_t>(y) * width + x] = pred(px) ? 1 : 0;
        }
    }
    return mask;
}

bool isRed(const uint8_t* px) {
    return px[0] > 120 && px[1] < 60 && px[2] < 60;
}
bool isGreenish(const uint8_t* px) {
    return px[1] > 128 && px[0] < 80 && px[2] < 80;
}
bool isBeacon(const uint8_t* px) {
    return std::abs(static_cast<int>(px[0]) - kBackground) > 2 ||
           std::abs(static_cast<int>(px[1]) - kBackground) > 2 ||
           std::abs(static_cast<int>(px[2]) - kBackground) > 2;
}

// 膨胀一格（八邻域）
Mask dilate(const Mask& mask, uint32_t width, uint32_t height) {
    Mask out(mask.size(), 0);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            if (!mask[static_cast<size_t>(y) * width + x]) {
                continue;
            }
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int64_t yy = static_cast<int64_t>(y) + dy;
                    const int64_t xx = static_cast<int64_t>(x) + dx;
                    if (yy >= 0 && yy < height && xx >= 0 && xx < width) {
                        out[static_cast<size_t>(yy) * width + static_cast<size_t>(xx)] = 1;
                    }
                }
            }
        }
    }
    return out;
}

// a 里为 1、b 里为 0 的像素数
size_t outsideOf(const Mask& a, const Mask& b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        n += a[i] && !b[i] ? 1 : 0;
    }
    return n;
}

size_t pixelIndex(uint32_t width, const glm::dvec2& continuous) {
    const int64_t x = static_cast<int64_t>(std::floor(continuous.x));
    const int64_t y = static_cast<int64_t>(std::floor(continuous.y));
    if (x < 0 || y < 0 || static_cast<uint32_t>(x) >= width) {
        throw std::runtime_error("采样的像素出了目标图");
    }
    return (static_cast<size_t>(y) * width + static_cast<size_t>(x)) * 4;
}

} // namespace

int main() {
    try {
        const char* validateEnv = std::getenv("PENELOPEIA_GPU_TEST_VALIDATE");
        const bool validate = validateEnv != nullptr && std::string_view(validateEnv) == "1";
        O5MInstance instance(O5MInstanceSpec{
            .applicationName = "penelopeia_foreground_test",
            .enableValidation = validate,
        });
        O5MDevice device = instance.createDevice();
        std::cout << "设备：" << device.getPhysicalDevice().getProperties().deviceName << '\n';

        vk::raii::CommandPool commandPool(device.getDevice(),
            vk::CommandPoolCreateInfo(vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                      device.getQueueFamilyIndex()));
        std::vector<FrameSync> frames;
        for (uint32_t i = 0; i < 2; ++i) {
            frames.push_back(makeFrameSync(device.getDevice(), commandPool));
        }

        TextureRing ring(device, kWidth, kHeight);
        Composer composer(device, kFormat, ring.setLayout(), true);
        Foreground layer(device, kFormat);
        OffscreenTarget target(device, kTarget, kFormat, 2);
        DepthTarget depth(device, kTarget, 2);
        WarpTarget warped(device, kTarget, ring.sampler(), 2);

        // 神经帧：均匀的深灰，每行按纹理环的行距补齐
        VideoFrame frame;
        frame.rgba.assign(ring.stagingBytes(), 0);
        for (uint32_t y = 0; y < kHeight; ++y) {
            uint8_t* row = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
            for (uint32_t x = 0; x < kWidth; ++x) {
                row[x * 4 + 0] = kBackground;
                row[x * 4 + 1] = kBackground;
                row[x * 4 + 2] = kBackground;
                row[x * 4 + 3] = 255;
            }
        }

        uint32_t drawCounter = 0;
        // 画一拍并读回：上传 frame，画 beacons（可以为空），warp 非空时先重投影。前景按 camera 投影
        const auto draw = [&](const fg::Camera& camera, const std::vector<fg::Beacon>& beacons,
                              const cam::Warp* warp = nullptr, OffscreenTarget* into = nullptr,
                              DepthTarget* depthInto = nullptr, WarpTarget* warpedInto = nullptr,
                              float zoom = 1.0f) {
            OffscreenTarget& t = into != nullptr ? *into : target;
            DepthTarget& d = depthInto != nullptr ? *depthInto : depth;
            const uint32_t slot = drawCounter % 2;
            ++drawCounter;
            FrameSync& f = frames[slot];
            waitFence(device.getDevice(), *f.fence);
            device.getDevice().resetFences(*f.fence);
            f.command.reset();
            const size_t texSlot = ring.stage(frame);
            Composer::Warp params;
            const Composer::Warp* warpArg = nullptr;
            if (warp != nullptr) {
                const WarpTarget::Slot s = warpedInto->slot(slot);
                params.image = s.image;
                params.view = s.view;
                params.set = s.set;
                params.extent = warpedInto->extent();
                params.rotation = glm::mat3(warp->rotation);
                params.fx = static_cast<float>(cam::kLakeIntrinsics.fx);
                params.fy = static_cast<float>(cam::kLakeIntrinsics.fy);
                params.cx = static_cast<float>(cam::kLakeIntrinsics.cx);
                params.cy = static_cast<float>(cam::kLakeIntrinsics.cy);
                params.zoom = zoom;
                warpArg = &params;
            }
            const DepthTarget::Slot ds = d.slot(slot);
            const Composer::Depth depthArg{ ds.image, ds.view, ds.extent };
            Composer::ForegroundLayer foreground;
            if (!beacons.empty()) {
                const vk::Rect2D rect = Composer::fitRect(vk::Extent2D{ kWidth, kHeight }, t.extent());
                foreground = [&layer, camera, rect, &beacons](vk::raii::CommandBuffer& cmd) {
                    layer.record(cmd, camera, rect, beacons);
                };
            }
            const Composer::Readback readback = t.readback();
            composer.draw(ring, texSlot, true, t.target(slot), Composer::Overlay{}, f.command, &f.fence,
                          nullptr, nullptr, &readback, nullptr, warpArg, &depthArg, foreground);
            waitFence(device.getDevice(), *f.fence);
            return t.readPixels();
        };

        const fg::Camera eye;
        fg::Beacon beacon;
        beacon.position = glm::dvec3(3.0, 0.0, 12.0);
        beacon.color = glm::vec3(1.0f, 0.0f, 0.0f);

        // PENELOPEIA_FG_DUMP=目录：把各项读回的画面存成 PNG，给人看（“留帧、1:1 看”）
        const char* dumpEnv = std::getenv("PENELOPEIA_FG_DUMP");
        const std::string dumpDir = dumpEnv != nullptr ? dumpEnv : "";
        const auto dump = [&](const char* name, OffscreenTarget& t) {
            if (!dumpDir.empty()) {
                t.savePng(dumpDir + "/" + name + ".png");
            }
        };

        // 没有信标的一拍：只有背景。先确认背景真的是那个深灰，信标的掩码才有意义
        {
            const std::vector<uint8_t> pixels = draw(eye, {});
            size_t bad = 0;
            for (size_t i = 0; i < pixels.size(); i += 4) {
                bad += pixels[i] != kBackground || pixels[i + 1] != kBackground || pixels[i + 2] != kBackground ? 1 : 0;
            }
            std::cout << "没有信标：不是背景色的像素 " << bad << " / " << pixels.size() / 4 << "\n";
            CHECK(bad == 0, "不画前景的一拍：背景原样上屏（合成通道带着深度附件，结果不变）");
        }

        // ---- 1. 轮廓对解析的投影 ----
        {
            const std::vector<uint8_t> pixels = draw(eye, { beacon });
            dump("1_silhouette", target);
            const Mask got = maskOf(pixels, kTarget.width, kTarget.height, isBeacon);
            const Mask want = hullMask(silhouette(eye, beacon, kTarget.width, kTarget.height),
                                       kTarget.width, kTarget.height);
            const size_t diff = symDiff(got, want);
            const size_t area = count(want);
            std::cout << "轮廓：信标盖住 " << count(got) << " 个像素，凸包是 " << area << " 个，两边不一样的 "
                      << diff << " 个\n";
            CHECK(area > 5000, "信标在画面里占了五千个像素以上，下面的比较才有意义");
            CHECK(diff * 100 <= area, "轮廓和解析的投影逐像素对得上：不一样的像素不到百分之一");
            CHECK(outsideOf(got, dilate(want, kTarget.width, kTarget.height)) == 0,
                  "信标的每个像素都在凸包往外一像素以内");
        }

        // ---- 2. 顶面看得到 ----
        // 相机在柱子正上方 20 u，竖直往下看：x 轴还是世界的 x，y 轴（向下）是世界的前方取负，z 轴（视线）是世界的下
        fg::Camera above;
        above.c2w = glm::dmat4(1.0);
        above.c2w[0] = glm::dvec4(1.0, 0.0, 0.0, 0.0);
        above.c2w[1] = glm::dvec4(0.0, 0.0, -1.0, 0.0);
        above.c2w[2] = glm::dvec4(0.0, 1.0, 0.0, 0.0);
        above.c2w[3] = glm::dvec4(beacon.position + glm::dvec3(0.0, -20.0, 0.0), 1.0);
        // 顶面正中的颜色：法线朝上，光心在正上方，顶面上没有亮带
        const glm::vec3 capShade = fg::shade(beacon.color, glm::vec3(0.0f, -1.0f, 0.0f), glm::vec3(0.0f, -1.0f, 0.0f),
                                             1.0, beacon.glow);
        const auto expectCap = [&](const char* what, const std::vector<uint8_t>& pixels, size_t index, float alpha) {
            std::cout << what << "：得到 (" << static_cast<int>(pixels[index]) << ", " << static_cast<int>(pixels[index + 1])
                      << ", " << static_cast<int>(pixels[index + 2]) << ")";
            bool ok = true;
            for (int c = 0; c < 3; ++c) {
                const double want = srgbByte(alpha * capShade[static_cast<size_t>(c)] + (1.0 - alpha) * linearOf(kBackground));
                ok = ok && std::abs(static_cast<int>(pixels[index + static_cast<size_t>(c)]) - static_cast<int>(want)) <= 3;
                std::cout << "，要 " << static_cast<int>(want);
            }
            std::cout << "\n";
            return ok;
        };
        {
            const std::vector<uint8_t> pixels = draw(above, { beacon });
            dump("2_cap", target);
            const glm::dvec2 topCentre = *fg::project(above, beacon.position + glm::dvec3(0.0, -beacon.height, 0.0),
                                                      kTarget.width, kTarget.height);
            const size_t index = pixelIndex(kTarget.width, topCentre);
            CHECK(expectCap("从上面看顶面正中", pixels, index, 1.0f), "顶面正中是顶面的颜色（着色对 fg::shade）");
            const uint8_t* px = &pixels[index];
            CHECK(isRed(px), "顶面留下来了：从上面看到的是红的顶面，不是背景，也不是柱子里面的背面");
        }

        // ---- 3. 前后关系 ----
        {
            fg::Beacon far = beacon;
            far.position = glm::dvec3(0.5, 0.0, 20.0);
            far.color = glm::vec3(0.0f, 0.0f, 1.0f);
            fg::Beacon near = beacon;
            near.position = glm::dvec3(0.0, 0.0, 10.0);
            // 给的顺序是远的在前：排序由 record 做，不能靠调用方
            const std::vector<uint8_t> pixels = draw(eye, { far, near });
            const size_t overlap = pixelIndex(kTarget.width, *fg::project(eye, glm::dvec3(0.12, -1.5, 10.0), kTarget.width, kTarget.height));
            const size_t farOnly = pixelIndex(kTarget.width, *fg::project(eye, glm::dvec3(0.75, -1.5, 20.0), kTarget.width, kTarget.height));
            std::cout << "前后：重叠处 (" << static_cast<int>(pixels[overlap]) << ", " << static_cast<int>(pixels[overlap + 1])
                      << ", " << static_cast<int>(pixels[overlap + 2]) << ")，远的露出来的那一条 ("
                      << static_cast<int>(pixels[farOnly]) << ", " << static_cast<int>(pixels[farOnly + 1]) << ", "
                      << static_cast<int>(pixels[farOnly + 2]) << ")\n";
            CHECK(isRed(&pixels[overlap]), "重叠处是近的那个的颜色：深度测试让近的挡住远的");
            const uint8_t* farPx = &pixels[farOnly];
            CHECK(farPx[2] > 120 && farPx[0] < 60, "远的那个在没被挡住的地方露出来");
        }

        // ---- 4. 半透明 ----
        {
            fg::Beacon faint = beacon;
            faint.alpha = 0.5f;
            const std::vector<uint8_t> pixels = draw(above, { faint });
            const size_t index = pixelIndex(kTarget.width, *fg::project(
                above, beacon.position + glm::dvec3(0.0, -beacon.height, 0.0), kTarget.width, kTarget.height));
            CHECK(expectCap("半透明的顶面正中", pixels, index, 0.5f), "alpha 0.5 的顶面和背景在线性里混");
        }

        // ---- 5. 和重投影后的背景对齐 ----
        {
            const cam::ReprojectConfig free{ .maxDeg = 180.0 };
            // 帧是按单位朝向（相机 A）生成的；玩家向右转了 10°、向下看了 3°（相机 B）
            const fg::Camera a;
            fg::Camera b;
            b.c2w = cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 10.0 / 45.0) *
                    cam::deltaFromAxes(cam::Axes{ .pitch = 1.0 }, 3.0 / 45.0);
            beacon.position = glm::dvec3(5.0, 0.0, 14.0);
            const cam::Warp w = *cam::reproject(a.c2w, b.c2w, free);
            CHECK(!w.clamped, "转 10° 多：没有钳制");

            // 源帧里按相机 A 把信标的轮廓画成绿的
            const Mask painted = hullMask(silhouette(a, beacon, kWidth, kHeight), kWidth, kHeight);
            CHECK(count(painted) > 1000, "画进源帧的轮廓有一千个像素以上");
            for (uint32_t y = 0; y < kHeight; ++y) {
                uint8_t* row = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
                for (uint32_t x = 0; x < kWidth; ++x) {
                    if (painted[static_cast<size_t>(y) * kWidth + x]) {
                        row[x * 4 + 0] = 0;
                        row[x * 4 + 1] = 255;
                        row[x * 4 + 2] = 0;
                    }
                }
            }

            // 前景的相机就是主循环用的那个：帧的朝向右乘转过去的旋转，位置是玩家此刻的
            const fg::Camera foregroundCamera{ cam::foregroundCamera(a.c2w, w, glm::dvec3(0.0)), cam::kLakeIntrinsics };
            const std::vector<uint8_t> pixels = draw(foregroundCamera, { beacon }, &w, nullptr, nullptr, &warped);
            dump("5_aligned", target);
            // 还回去：后面的测试还要均匀的背景
            for (uint32_t y = 0; y < kHeight; ++y) {
                uint8_t* row = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
                for (uint32_t x = 0; x < kWidth; ++x) {
                    if (painted[static_cast<size_t>(y) * kWidth + x]) {
                        row[x * 4 + 0] = kBackground;
                        row[x * 4 + 1] = kBackground;
                        row[x * 4 + 2] = kBackground;
                    }
                }
            }

            const Mask red = maskOf(pixels, kTarget.width, kTarget.height, isRed);
            const Mask green = maskOf(pixels, kTarget.width, kTarget.height, isGreenish);
            const Mask hullB = hullMask(silhouette(foregroundCamera, beacon, kTarget.width, kTarget.height),
                                        kTarget.width, kTarget.height);
            const Mask hullA = hullMask(silhouette(a, beacon, kTarget.width, kTarget.height), kTarget.width, kTarget.height);
            const Mask nearB = dilate(hullB, kTarget.width, kTarget.height);
            const Mask nearNearB = dilate(nearB, kTarget.width, kTarget.height);   // 往外两像素
            Mask shown(hullB.size(), 0);                 // 重投影后的轮廓和前景合起来占的地方
            for (size_t i = 0; i < shown.size(); ++i) {
                shown[i] = red[i] || green[i] ? 1 : 0;
            }
            const Mask nearShown = dilate(shown, kTarget.width, kTarget.height);
            const Mask nearNearShown = dilate(nearShown, kTarget.width, kTarget.height);
            const size_t area = count(hullB);
            const size_t redDiff = symDiff(red, hullB);
            const size_t greenFar = outsideOf(green, nearB);          // 绿轮廓露出凸包两像素以外的像素
            const size_t shownFar = outsideOf(shown, nearNearB);      // 画了、凸包往外两像素以外没有的像素
            const size_t hole = outsideOf(hullB, nearShown);          // 凸包里、离画的地方一像素以上都没有的像素
            const size_t staleHole = outsideOf(hullA, nearShown);     // 对照：按相机 A 的凸包有多少没被画到
            std::cout << "对齐：凸包 B " << area << " 个像素，前景 " << count(red) << " 个，前景对凸包 B 差 " << redDiff
                      << "；露出凸包两像素以外的绿 " << greenFar << " 个；画到凸包外两像素以外的 " << shownFar
                      << " 个；凸包里没画到的 " << hole << " 个；对照（凸包 A " << count(hullA) << " 个像素）里没画到的 "
                      << staleHole << " 个\n";
            CHECK(area > 2000, "信标在画面里占了两千个像素以上，下面的比较才有意义");
            CHECK(redDiff * 100 <= area, "重投影的那一拍，前景按玩家此刻的相机投影：和相机 B 的凸包对得上");
            CHECK(greenFar * 100 <= area, "源帧里画的轮廓经重投影，落在相机 B 的凸包上（露出来的只是边上插值模糊的一两个像素）");
            CHECK(shownFar * 100 <= area, "前景和重投影后的轮廓都没有画到凸包往外两像素以外");
            CHECK(hole * 100 <= area, "凸包里没有被漏掉的地方：前景把重投影后的轮廓盖住了");
            CHECK(staleHole * 2 >= count(hullA), "对照：同一个画面对相机 A 的凸包（没转过去的那个位置）有一半以上没画到，上面核的才是“对齐”");

            // ---- 5b. 2× 望远镜下前景与缩放背景对齐（C14） ----
            for (uint32_t y = 0; y < kHeight; ++y) {
                uint8_t* row = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
                for (uint32_t x = 0; x < kWidth; ++x) {
                    if (painted[static_cast<size_t>(y) * kWidth + x]) {
                        row[x * 4 + 0] = 0;
                        row[x * 4 + 1] = 255;
                        row[x * 4 + 2] = 0;
                    }
                }
            }
            const cam::Intrinsics k2x{
                cam::kLakeIntrinsics.fx * 2.0, cam::kLakeIntrinsics.fy * 2.0,
                cam::kLakeIntrinsics.cx, cam::kLakeIntrinsics.cy
            };
            const fg::Camera fgZoom{ cam::foregroundCamera(a.c2w, w, glm::dvec3(0.0)), k2x };
            const std::vector<uint8_t> zoomPixels = draw(fgZoom, { beacon }, &w, nullptr, nullptr, &warped, 2.0f);
            for (uint32_t y = 0; y < kHeight; ++y) {
                uint8_t* row = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
                for (uint32_t x = 0; x < kWidth; ++x) {
                    if (painted[static_cast<size_t>(y) * kWidth + x]) {
                        row[x * 4 + 0] = kBackground;
                        row[x * 4 + 1] = kBackground;
                        row[x * 4 + 2] = kBackground;
                    }
                }
            }
            const Mask zRed = maskOf(zoomPixels, kTarget.width, kTarget.height, isRed);
            const Mask zGreen = maskOf(zoomPixels, kTarget.width, kTarget.height, isGreenish);
            const Mask hull2x = hullMask(silhouette(fgZoom, beacon, kTarget.width, kTarget.height),
                                         kTarget.width, kTarget.height);
            const Mask near2x = dilate(dilate(hull2x, kTarget.width, kTarget.height), kTarget.width, kTarget.height);
            const size_t area2x = count(hull2x);
            const size_t zRedDiff = symDiff(zRed, hull2x);
            const size_t zGreenFar = outsideOf(zGreen, near2x);
            std::cout << "2× 望远镜对齐：凸包 " << area2x << " 像素，前景差 " << zRedDiff
                      << "，露出两像素外的绿 " << zGreenFar << "\n";
            CHECK(area2x > area * 2, "2× 望远镜下信标面积显著放大（部分被视口边缘裁掉仍超 2 倍）");
            CHECK(zRedDiff * 100 <= area2x, "2× 望远镜下前景与缩放后凸包逐像素对得上");
            CHECK(zGreenFar * 100 <= area2x, "2× 望远镜下重投影背景轮廓被前景完整盖住，无错位");
        }

        // ---- 6. 宽高比不同：黑边里不画 ----
        {
            const vk::Extent2D tall{ 1200, 928 };
            OffscreenTarget tallTarget(device, tall, kFormat, 2);
            DepthTarget tallDepth(device, tall, 2);
            fg::Beacon huge = beacon;
            huge.position = glm::dvec3(0.0, 0.0, 1.0);     // 贴着脸：柱子从画面底下伸到画面外头去
            const std::vector<uint8_t> pixels = draw(eye, { huge }, nullptr, &tallTarget, &tallDepth);
            const vk::Rect2D rect = Composer::fitRect(vk::Extent2D{ kWidth, kHeight }, tall);
            size_t inBars = 0;
            for (uint32_t y = 0; y < tall.height; ++y) {
                const bool rowInside = y >= static_cast<uint32_t>(rect.offset.y) &&
                                       y < static_cast<uint32_t>(rect.offset.y) + rect.extent.height;
                for (uint32_t x = 0; x < tall.width; ++x) {
                    const uint8_t* px = &pixels[(static_cast<size_t>(y) * tall.width + x) * 4];
                    if (!rowInside && (px[0] != 0 || px[1] != 0 || px[2] != 0)) {
                        ++inBars;
                    }
                }
            }
            // 画面里的最上面一行：信标伸到了绘制矩形的顶上
            size_t topRowRed = 0;
            for (uint32_t x = 0; x < rect.extent.width; ++x) {
                topRowRed += isRed(&pixels[(static_cast<size_t>(rect.offset.y) * tall.width + rect.offset.x + x) * 4]) ? 1 : 0;
            }
            std::cout << "黑边：黑边里的非黑像素 " << inBars << " 个，绘制矩形最上面一行的红像素 " << topRowRed
                      << " / " << rect.extent.width << "\n";
            CHECK(topRowRed * 4 > rect.extent.width, "信标一直画到绘制矩形的顶上（四分之一以上的像素是红的）");
            CHECK(inBars == 0, "黑边里一个像素都没画：信标伸到绘制矩形外面去的部分被裁掉了");
        }

        // ---- 7. 逐拍留图的读回缓冲按帧槽分开 ----
        // 两拍同时在飞（主循环里有帧槽数那么拍同时在飞），各写各的缓冲，画面不同：近处一根信标、远处一根。
        // 都完成以后，每一份和截图那条路（共享的一份缓冲，画一拍等一拍）画出来的同样内容逐字节相同；
        // 共享的那一份里还是它最后一次装的画面，没有被这两拍的读回动过
        {
            fg::Beacon far = beacon;
            far.position = glm::dvec3(-4.0, 0.0, 30.0);
            const std::vector<uint8_t> refNear = draw(eye, { beacon });
            const std::vector<uint8_t> refFar = draw(eye, { far });
            CHECK(refNear != refFar, "两张参照的画面不一样，下面的比较才有意义");

            // 录并提交一拍到第 slot 槽，读回也写进第 slot 槽自己的缓冲；不等它完成
            const auto submit = [&](uint32_t slot, const fg::Beacon& b) {
                FrameSync& f = frames[slot];
                device.getDevice().resetFences(*f.fence);
                f.command.reset();
                const size_t texSlot = ring.stage(frame);
                const DepthTarget::Slot ds = depth.slot(slot);
                const Composer::Depth depthArg{ ds.image, ds.view, ds.extent };
                const vk::Rect2D rect = Composer::fitRect(vk::Extent2D{ kWidth, kHeight }, target.extent());
                Composer::ForegroundLayer foreground = [&layer, rect, &b, eye](vk::raii::CommandBuffer& cmd) {
                    layer.record(cmd, eye, rect, { b });
                };
                const Composer::Readback readback = target.beatReadback(slot);
                composer.draw(ring, texSlot, true, target.target(slot), Composer::Overlay{}, f.command, &f.fence,
                              nullptr, nullptr, &readback, nullptr, nullptr, &depthArg, foreground);
            };
            submit(0, beacon);
            submit(1, far);
            waitFence(device.getDevice(), *frames[0].fence);
            const std::vector<uint8_t> near = target.readBeatPixels(0);
            waitFence(device.getDevice(), *frames[1].fence);
            const std::vector<uint8_t> farPixels = target.readBeatPixels(1);
            CHECK(near == refNear, "第 0 槽的读回缓冲里是第 0 槽那一拍的画面");
            CHECK(farPixels == refFar, "第 1 槽的读回缓冲里是第 1 槽那一拍的画面");
            CHECK(target.readPixels() == refFar, "截图用的那一份缓冲没有被逐拍留图的读回动过");
        }

        if (g_failures == 0) {
            std::cout << "[PASS] foreground: " << g_checks << " checks\n";
        } else {
            std::cerr << "[FAIL] foreground: " << g_failures << " of " << g_checks << " checks failed\n";
        }
        return g_failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] foreground: " << e.what() << "\n";
        return 1;
    }
}
