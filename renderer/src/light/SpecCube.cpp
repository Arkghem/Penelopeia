#include "light/SpecCube.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "light/ImageLight.h"        // Estimate 的完整定义、srgbToLinear

namespace light {
namespace {

// GLSL 的 cubemap 面序和 uv 公式（Vulkan 同一套）：主轴取最大的那个分量，sc、tc 按表，u、v 是 0 到 1。
// face 0 到 5 是 +X、−X、+Y、−Y、+Z、−Z
void cubeFace(const glm::dvec3& d, int& face, float& u, float& v) {
    const double ax = std::abs(d.x), ay = std::abs(d.y), az = std::abs(d.z);
    double sc = 0.0, tc = 0.0, ma = 0.0;
    if (ax >= ay && ax >= az) {
        if (d.x > 0.0) {
            face = 0;
            sc = -d.z;
            tc = -d.y;
        } else {
            face = 1;
            sc = d.z;
            tc = -d.y;
        }
        ma = ax;
    } else if (ay >= az) {
        if (d.y > 0.0) {
            face = 2;
            sc = d.x;
            tc = d.z;
        } else {
            face = 3;
            sc = d.x;
            tc = -d.z;
        }
        ma = ay;
    } else {
        if (d.z > 0.0) {
            face = 4;
            sc = d.x;
            tc = -d.y;
        } else {
            face = 5;
            sc = -d.x;
            tc = -d.y;
        }
        ma = az;
    }
    u = static_cast<float>(0.5 * (sc / ma + 1.0));
    v = static_cast<float>(0.5 * (tc / ma + 1.0));
}

// 面内坐标的方向：cubeFace 的逆。u、v 是 0 到 1（面的内部，texel 中心在 (i + 0.5)/size）
glm::dvec3 faceDirection(int face, double u, double v) {
    const double sc = 2.0 * u - 1.0, tc = 2.0 * v - 1.0;
    switch (face) {
        case 0: return glm::dvec3(1.0, -tc, -sc);
        case 1: return glm::dvec3(-1.0, -tc, sc);
        case 2: return glm::dvec3(sc, 1.0, tc);
        case 3: return glm::dvec3(sc, -1.0, -tc);
        case 4: return glm::dvec3(sc, -tc, 1.0);
        default: return glm::dvec3(-sc, -tc, -1.0);
    }
}

// 从 rgba（8 位 sRGB，w×h）在 (x, y) 处双线性采一个线性的颜色；出界的 clamp 到边上
glm::vec3 sampleFrameLinear(const uint8_t* rgba, uint32_t w, uint32_t h, double x, double y) {
    const double fx = std::clamp(x - 0.5, 0.0, static_cast<double>(w) - 1.0);
    const double fy = std::clamp(y - 0.5, 0.0, static_cast<double>(h) - 1.0);
    const uint32_t x0 = static_cast<uint32_t>(fx), y0 = static_cast<uint32_t>(fy);
    const uint32_t x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    const double ax = fx - x0, ay = fy - y0;
    auto texel = [&](uint32_t tx, uint32_t ty) {
        const uint8_t* p = rgba + (static_cast<size_t>(ty) * w + tx) * 4;
        return glm::dvec3(srgbToLinear(p[0]), srgbToLinear(p[1]), srgbToLinear(p[2]));
    };
    const glm::dvec3 top = texel(x0, y0) * (1.0 - ax) + texel(x1, y0) * ax;
    const glm::dvec3 bottom = texel(x0, y1) * (1.0 - ax) + texel(x1, y1) * ax;
    return glm::vec3(top * (1.0 - ay) + bottom * ay);
}

}  // namespace

void SpecCube::paint(const uint8_t* rgba, uint32_t w, uint32_t h, const cam::Intrinsics& k,
                     const glm::dmat3& frameToBase, const Estimate& sh) {
    const glm::dmat3 baseToFrame = glm::transpose(frameToBase);
    for (int face = 0; face < 6; ++face) {
        for (uint32_t t = 0; t < kSize; ++t) {
            for (uint32_t s = 0; s < kSize; ++s) {
                const uint32_t idx = t * kSize + s;
                const double u = (static_cast<double>(s) + 0.5) / kSize;
                const double v = (static_cast<double>(t) + 0.5) / kSize;
                const glm::dvec3 dir = faceDirection(face, u, v);
                const glm::dvec3 inFrame = baseToFrame * dir;
                bool painted = false;
                if (inFrame.z > 0.0) {
                    const double x = k.fx * inFrame.x / inFrame.z + k.cx;
                    const double y = k.fy * inFrame.y / inFrame.z + k.cy;
                    if (x >= 0.0 && y >= 0.0 && x < static_cast<double>(w) && y < static_cast<double>(h)) {
                        levels[0][face][idx] = sampleFrameLinear(rgba, w, h, x, y);
                        painted = true;
                    }
                }
                if (painted) {
                    covered[face][idx] = true;
                } else if (!covered[face][idx]) {
                    // 没看到过的方向：一阶模型补（C19 的 env0/env1，基准的坐标里，和着色器的环境光同一条式子）
                    levels[0][face][idx] = glm::vec3(glm::max(sh.env0 + sh.env1 * dir, glm::dvec3(0.0)));
                }
            }
        }
    }
    // 盒滤波的 mip 链：每个更粗的 texel 是上一级四个的平均（尺寸都是偶数的幂，不用补边）
    for (int l = 1; l < kLevels; ++l) {
        const uint32_t size = levelSize(l), prev = levelSize(l - 1);
        for (int face = 0; face < 6; ++face) {
            for (uint32_t t = 0; t < size; ++t) {
                for (uint32_t s = 0; s < size; ++s) {
                    const glm::vec3 a = levels[l - 1][face][(2 * t) * prev + 2 * s];
                    const glm::vec3 b = levels[l - 1][face][(2 * t) * prev + 2 * s + 1];
                    const glm::vec3 c = levels[l - 1][face][(2 * t + 1) * prev + 2 * s];
                    const glm::vec3 d = levels[l - 1][face][(2 * t + 1) * prev + 2 * s + 1];
                    levels[l][face][t * size + s] = (a + b + c + d) * 0.25f;
                }
            }
        }
    }
    ++generation;
}

void SpecCube::reset(void) {
    std::memset(covered, 0, sizeof(covered));
}

glm::vec3 SpecCube::sample(const glm::vec3& direction, float lod) const {
    int face = 0;
    float u = 0.0f, v = 0.0f;
    cubeFace(glm::dvec3(direction), face, u, v);
    const float clamped = std::clamp(lod, 0.0f, static_cast<float>(kLevels - 1));
    const int lo = std::min(static_cast<int>(clamped), kLevels - 1);
    const int hi = std::min(lo + 1, kLevels - 1);
    const float frac = clamped - static_cast<float>(lo);
    auto atLevel = [&](int level) {
        const uint32_t size = levelSize(level);
        const double fx = std::clamp(static_cast<double>(u) * size - 0.5, 0.0, static_cast<double>(size) - 1.0);
        const double fy = std::clamp(static_cast<double>(v) * size - 0.5, 0.0, static_cast<double>(size) - 1.0);
        const uint32_t x0 = static_cast<uint32_t>(fx), y0 = static_cast<uint32_t>(fy);
        const uint32_t x1 = std::min(x0 + 1, size - 1), y1 = std::min(y0 + 1, size - 1);
        const float ax = static_cast<float>(fx - x0), ay = static_cast<float>(fy - y0);
        const glm::vec3 top = levels[level][face][y0 * size + x0] * (1.0f - ax) + levels[level][face][y0 * size + x1] * ax;
        const glm::vec3 bottom = levels[level][face][y1 * size + x0] * (1.0f - ax) + levels[level][face][y1 * size + x1] * ax;
        return top * (1.0f - ay) + bottom * ay;
    };
    return glm::mix(atLevel(lo), atLevel(hi), frac);
}

}  // namespace light
