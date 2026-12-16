#include "render/Drone.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>

#include <glm/gtc/matrix_transform.hpp>

#include "render/SceneTarget.h"

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr float kPiF = 3.14159265358979f;
constexpr uint32_t kMaxMaterials = 32;      // 材质的表的大小，着色器里也是这个数
constexpr double kNear = drone::kNearPlane; // 平面不被裁掉的最小深度（u），和书签分支里的前景层一样
constexpr double kPivotCentreTolerance = 0.3;   // 枢轴：部件包围球的球心离节点的原点不到半径的这么多，才算以它为毂（三叶桨是 0.25）

// 每帧的相机和灯光，std140：九个 vec4。不用 mat4，std140 和 std430 的排法就吵不起来。
struct FrameUniforms {
    glm::vec4 r0{ 1.0f, 0.0f, 0.0f, 0.0f };   // 基准 → 相机的旋转的三行，第四个数是平移
    glm::vec4 r1{ 0.0f, 1.0f, 0.0f, 0.0f };
    glm::vec4 r2{ 0.0f, 0.0f, 1.0f, 0.0f };
    glm::vec4 k{ 1.0f, 1.0f, 0.0f, 0.0f };    // fx fy cx cy，绘制区域的像素单位，像素中心在 +0.5
    glm::vec4 view{ 1.0f, 1.0f, 0.0f, 0.0f }; // 绘制区域的宽、高、近平面（u）、0
    glm::vec4 cameraPos{ 0.0f };              // 相机在基准里的位置
    glm::vec4 toSun{ 0.0f, 0.0f, 1.0f, 0.0f };
    glm::vec4 sun{ 0.0f };
    glm::vec4 ambient{ 0.0f };
    glm::vec4 env1x{ 0.0f };                  // 环境光的一阶项（C19）：沿 x、y、z 轴的斜率，各是一个颜色；第四个数空着
    glm::vec4 env1y{ 0.0f };
    glm::vec4 env1z{ 0.0f };
    // 材质的现场旋钮（12 月 16 日）：x 金属度的加成（加到采样的金属度上）、y 粗糙度的缩放（乘在采样的粗糙度上）。
    // 中性值 0 和 1 逐字节不变；z、w 空着
    glm::vec4 metal{ 0.0f, 1.0f, 0.0f, 0.0f };
    // 溶解噪声（C21）：强度、上屏的神经帧的序号（噪声的种子）、颗粒的幅度、噪声的格子（像素）。原来的片元着色器不读它
    glm::vec4 dissolve{ 0.0f };
};
static_assert(sizeof(FrameUniforms) == 224);

// 和 o-5M 的 MaterialParamsGLSL 同一个排法（4 个 vec4），std140 的数组里每个元素 64 字节。
struct alignas(16) MaterialUniforms {
    glm::vec4 albedoFactor{ 1.0f, 1.0f, 1.0f, 1.0f };
    glm::vec4 mrFactor{ 1.0f, 1.0f, 0.0f, 0.0f };
    glm::vec4 emissiveFactor{ 0.0f, 0.0f, 0.0f, 1.0f };
    glm::vec4 flags{ 0.0f, 0.5f, 1.0f, 1.0f };
};
static_assert(sizeof(MaterialUniforms) == 64);
struct alignas(16) MaterialsUniforms {
    MaterialUniforms items[kMaxMaterials];
};

// push constant：模型的矩阵（64）、材质的序号、不透明度、溶解噪声里“细的部分”的旗子和机体的竖直轴（只有带溶解的那份
// 着色器读）。竖直轴按 16 字节对齐（着色器里是 std430 的 vec4）
struct DronePush {
    glm::mat4 model{ 1.0f };
    uint32_t material = 0;
    float opacity = 1.0f;
    float thin = 0.0f;
    alignas(16) glm::vec4 up{ 0.0f, 0.0f, 1.0f, 0.0f };
};
static_assert(sizeof(DronePush) == 96);
static_assert(offsetof(DronePush, up) == 80);

// 模型坐标 → 基准，再 → 像素，和 cam::reproject 同一条针孔投影。让 w = z：
//   NDC 的 x = 2u/宽 − 1，u = fx·x/z + cx，所以 clip 的 x = 2·(fx·x + cx·z)/宽 − z。
// 深度是线性的 (z − 近平面)/z，单调就够：只比远近。y 向下，和 Vulkan 的 NDC 一致，不用翻。
const char* kVert = R"GLSL(
#version 450
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec4 inNormal;     // xyz 法线；w 是副切线的正负号，0 表示没有切线
layout(location = 2) in vec3 inTangent;
layout(location = 3) in vec2 inUV;
layout(location = 4) in vec3 inColor;

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec3 vTangent;
layout(location = 3) out float vBitangentSign;
layout(location = 4) out vec2 vUV;
layout(location = 5) out vec3 vColor;

layout(set = 0, binding = 0) uniform Frame {
    vec4 r0;         // 基准 → 相机的旋转的三行，第四个数是平移
    vec4 r1;
    vec4 r2;
    vec4 k;          // fx fy cx cy，绘制区域的像素单位，像素中心在 +0.5
    vec4 view;       // 绘制区域的宽、高、近平面（u）、0
    vec4 cameraPos;  // 相机在基准里的位置
    vec4 toSun;      // 指向太阳的方向（基准的坐标，已归一）
    vec4 sun;        // 太阳的辐亮度
    vec4 ambient;    // 环境光的各向同性项
    vec4 env1x; vec4 env1y; vec4 env1z;    // 环境光的一阶项（C19）：沿三个轴的斜率，各是一个颜色
} frame;

layout(push_constant) uniform Push {
    mat4 model;      // 模型的坐标 → 基准
    uint material;
    float opacity;
} pc;

void main() {
    vec4 world = pc.model * vec4(inPosition, 1.0);
    vec3 cam = vec3(dot(frame.r0.xyz, world.xyz) + frame.r0.w,
                    dot(frame.r1.xyz, world.xyz) + frame.r1.w,
                    dot(frame.r2.xyz, world.xyz) + frame.r2.w);
    // 模型的矩阵只有旋转和均匀缩放，法线归一一下就行（片元着色器里归一）
    vWorldPos = world.xyz;
    vNormal = mat3(pc.model) * inNormal.xyz;
    vTangent = mat3(pc.model) * inTangent;
    vBitangentSign = inNormal.w;
    vUV = inUV;
    vColor = inColor;
    float px = frame.k.x * cam.x + frame.k.z * cam.z;
    float py = frame.k.y * cam.y + frame.k.w * cam.z;
    gl_Position = vec4(2.0 * px / frame.view.x - cam.z, 2.0 * py / frame.view.y - cam.z,
                       cam.z - frame.view.z, cam.z);
}
)GLSL";

// Cook-Torrance 照上游的 shaders/pbr/pbr.glsl 抄（o-5M，提交 2d26c70）：法线分布是 GGX（α = 粗糙度的平方），
// 遮蔽是 Smith 的（和高度相关的那种），菲涅耳是 Schlick 的，F0 在 0.04 和反照率之间按金属度混。
// 一盏太阳加环境光；环境光只算漫反射（镜面的环境光要预过滤的立方图，排在“应该有”里），是一阶的球谐：法线 n 的
// 环境光是 max(ambient + env1·n, 0)，从上屏的神经帧里解算来（C19，light/ImageLight）。CPU 版是 drone::shade。
const char* kFrag = R"GLSL(
#version 450
layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec3 vTangent;
layout(location = 3) in float vBitangentSign;
layout(location = 4) in vec2 vUV;
layout(location = 5) in vec3 vColor;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform Frame {
    vec4 r0; vec4 r1; vec4 r2; vec4 k; vec4 view; vec4 cameraPos; vec4 toSun; vec4 sun; vec4 ambient;
    vec4 env1x; vec4 env1y; vec4 env1z;
    vec4 metal;    // x 金属度的加成（加法）、y 粗糙度的缩放（乘法），现场调；0 和 1 是原来的样子
#ifdef PENELOPEIA_DISSOLVE
    vec4 dissolve;  // x 强度、y 上屏的神经帧的序号、z 颗粒的幅度、w 噪声的格子（像素）
#endif
} frame;

layout(set = 0, binding = 1) uniform samplerCube uEnv;   // 镜面环境光（C22）：持久立方图，CPU 上从神经帧画

struct MaterialParams {
    vec4 albedoFactor;
    vec4 mrFactor;
    vec4 emissiveFactor;
    vec4 flags;      // x: 旗子（第 0 位双面，第 1、2 位 alphaMode：0 不透明、1 镂空、2 混合）；y: alphaCutoff；z: 法线的强度；w: 遮蔽的强度
};
layout(set = 1, binding = 0) uniform Materials { MaterialParams items[32]; } materials;

layout(set = 2, binding = 0) uniform sampler2D uBaseColorMap;
layout(set = 2, binding = 1) uniform sampler2D uMetallicRoughnessMap;
layout(set = 2, binding = 2) uniform sampler2D uNormalMap;
layout(set = 2, binding = 3) uniform sampler2D uOcclusionMap;
layout(set = 2, binding = 4) uniform sampler2D uEmissiveMap;

layout(push_constant) uniform Push {
    mat4 model;
    uint material;
    float opacity;
#ifdef PENELOPEIA_DISSOLVE
    float thin;     // 细的部分（桨叶、桨盘、模型自己的桨）是 1：整体溶
    vec4 up;        // 机体的竖直轴（基准的坐标，未归一）：朝上的面不算轮廓
#endif
} pc;

const float PI = 3.14159265;

#ifdef PENELOPEIA_DISSOLVE
// 溶解噪声（C21）。CPU 版是 drone::dissolveHash、dissolveNoise、dissolveEdge、dissolveCoverage、dissolveGrain，改一处要改另一处。
float dissolveHash(uvec2 p, uint seed) {
    uint h = p.x * 1973u + p.y * 9277u + seed * 26699u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= h >> 16u;
    return float(h & 0xFFFFFFu) / 16777216.0;
}

float dissolveLattice(vec2 p, uint seed) {
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    ivec2 c = ivec2(floor(p));
    float a = dissolveHash(uvec2(c), seed);
    float b = dissolveHash(uvec2(c + ivec2(1, 0)), seed);
    float d = dissolveHash(uvec2(c + ivec2(0, 1)), seed);
    float e = dissolveHash(uvec2(c + ivec2(1, 1)), seed);
    return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}

float dissolveNoise(vec2 pixel, float cell, uint seed) {
    vec2 p = pixel / cell;
    return 0.65 * dissolveLattice(p, seed) + 0.35 * dissolveLattice(p * 2.7 + vec2(17.3), seed ^ 0x9e3779b9u);
}

// 轮廓的份额：法线和视线的点积的绝对值是 facing，入射角 50 度以内是 0、87 度以外是 1。朝上的面（topness 接近 1）从追尾
// 相机看本来就是掠射的，不算轮廓，份额乘 (1 − 0.7·topness)
float dissolveEdge(float facing, float topness) {
    float t = clamp((1.0 - facing - 0.35) / 0.6, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t) * (1.0 - 0.7 * topness);
}
#endif

float Chi(float param) {
    return param > 0.0 ? 1.0 : 0.0;
}

float GGXLambda(float NdotS, float alpha) {
    NdotS = clamp(NdotS, 1e-4, 1.0 - 1e-4);
    float a = NdotS / (alpha * sqrt(1.0 - NdotS * NdotS));
    return (sqrt(1.0 + 1.0 / (a * a)) - 1.0) / 2.0;
}

float geometrySmithHeightRelated(float NdotV, float NdotL, float roughness) {
    return Chi(NdotV) * Chi(NdotL) / (1.0 + GGXLambda(NdotL, roughness * roughness) + GGXLambda(NdotV, roughness * roughness));
}

float distributionGGX(float NdotH, float alpha) {
    float tmp = (NdotH * NdotH) * (alpha * alpha - 1.0) + 1.0;
    return Chi(NdotH) * alpha * alpha / (PI * tmp * tmp);
}

vec3 fresnelSchlick(float VdotH, vec3 F0) {
    float tmp = 1.0 - max(VdotH, 0.0);
    return F0 + (1.0 - F0) * tmp * tmp * tmp * tmp * tmp;
}

// 环境镜面的 BRDF（Karis 的移动端近似，UE4 的 EnvironmentBRDF）：F0、粗糙度、NdotV 给出
// F0 × 缩放 + 偏置。CPU 版是 Drone.cpp 里 drone::shade 用的同一条式子（droneTest 对拍）
vec3 envBRDFApprox(vec3 f0, float roughness, float noV) {
    const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * noV)) * r.x + r.y;
    vec2 ab = vec2(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + ab.y;
}

void main() {
    MaterialParams mat = materials.items[pc.material];
    vec4 base = mat.albedoFactor * vec4(vColor, 1.0) * texture(uBaseColorMap, vUV);
    float flags = mat.flags.x;
    float alphaMode = mod(floor(flags / 2.0), 4.0);
    // 镂空的材质：不到阈值的片元丢掉
    if (alphaMode > 0.5 && alphaMode < 1.5 && base.a < mat.flags.y) {
        discard;
    }
    vec3 V = normalize(frame.cameraPos.xyz - vWorldPos);
    vec3 N = normalize(vNormal);
    // 双面的材质：背面把法线翻过来
    if (mod(flags, 2.0) > 0.5 && dot(N, V) < 0.0) {
        N = -N;
    }
    uint seed = 0u;
    float grainScale = 0.0;
#ifdef PENELOPEIA_DISSOLVE
    // 溶解噪声（C21）：留下来的概率不到 1 的片元，按像素和上屏的神经帧做哈希决定去留。轮廓附近（法线和视线接近垂直）
    // 和细的部分留下来的少，机体内部是 1。丢掉的片元不写深度，那一像素就是背景。易溶的程度也给颗粒用
    if (frame.dissolve.x > 0.0) {
        // 朝上的面不算轮廓：法线和机体竖直轴的点积的正部。模型的坐标里竖直轴不是 z（glTF 是 y 向上），所以由 CPU 给
        float topness = max(dot(N, normalize(pc.up.xyz)), 0.0);
        float suscept = min(frame.dissolve.x * (dissolveEdge(abs(dot(N, V)), topness) + pc.thin), 1.0);
        seed = uint(frame.dissolve.y + 0.5);
        float noise = dissolveNoise(gl_FragCoord.xy, frame.dissolve.w, seed);
        if (dissolveHash(uvec2(gl_FragCoord.xy), seed) >= 1.0 - suscept * (0.2 + 0.8 * noise)) {
            discard;
        }
        grainScale = frame.dissolve.z * (0.35 + 0.65 * suscept / frame.dissolve.x);
    }
#endif
    // 法线贴图：切线、副切线、法线成一组，副切线的正负号来自 glTF 的 TANGENT.w。没有切线就不用法线贴图
    float sign_b = vBitangentSign;
    if (abs(sign_b) > 0.5 && dot(vTangent, vTangent) > 1e-12) {
        vec3 T = normalize(vTangent - N * dot(N, vTangent));
        vec3 B = cross(N, T) * sign_b;
        vec3 normalTexel = vec3(texture(uNormalMap, vUV)) * 2.0 - 1.0;
        normalTexel.xy *= mat.flags.z;
        N = normalize(mat3(T, B, N) * normalTexel);
    }
    vec4 mr = texture(uMetallicRoughnessMap, vUV);
    float metallic = clamp(mat.mrFactor.x * mr.b + frame.metal.x, 0.0, 1.0);
    float roughness = clamp(mat.mrFactor.y * mr.g * frame.metal.y, 0.05, 1.0);
    float ao = 1.0 + mat.flags.w * (texture(uOcclusionMap, vUV).r - 1.0);
    vec3 emissive = mat.emissiveFactor.rgb * texture(uEmissiveMap, vUV).rgb * mat.emissiveFactor.w;

    vec3 F0 = mix(vec3(0.04), base.rgb, metallic);
    vec3 Lo = vec3(0.0);
    vec3 L = normalize(frame.toSun.xyz);
    float NdotL = dot(N, L);
    if (NdotL > 0.0) {
        vec3 H = normalize(L + V);
        float NdotH = dot(H, N);
        float NdotV = max(dot(N, V), 1e-4);
        float NdotLc = max(NdotL, 1e-4);
        float VdotH = dot(V, H);
        vec3 F = fresnelSchlick(VdotH, F0);
        vec3 spec = F * geometrySmithHeightRelated(NdotV, NdotLc, roughness)
                        * distributionGGX(NdotH, roughness * roughness) / (4.0 * NdotLc * NdotV);
        vec3 diff = (1.0 - F) * (1.0 - metallic) * base.rgb / PI;
        Lo += (spec + diff) * frame.sun.rgb * NdotL;
    }
    vec3 env = max(frame.ambient.rgb + frame.env1x.xyz * N.x + frame.env1y.xyz * N.y + frame.env1z.xyz * N.z, vec3(0.0));
    vec3 ambient = base.rgb * (1.0 - metallic) * env * ao;
    vec3 colour = Lo + ambient + emissive;
    // 镜面环境光（C22）：持久立方图按反射方向采、粗糙度取 lod（六级，lod = 粗糙度 × 5），BRDF 用上面的近似。
    // 旗子是 frame.metal.z（关着不走这一段，逐字节不变）
    if (frame.metal.z > 0.0) {
        vec3 r = reflect(-V, N);
        vec3 pre = textureLod(uEnv, r, roughness * frame.metal.w).rgb;
        vec3 f0 = mix(vec3(0.04), base.rgb, metallic);
        colour += pre * envBRDFApprox(f0, roughness, max(dot(N, V), 0.0)) * ao;
    }
#ifdef PENELOPEIA_DISSOLVE
    // 颗粒：乘性的，按像素和神经帧做哈希；整个表面都有一点，易溶的地方更重
    if (grainScale > 0.0) {
        colour *= 1.0 + grainScale * (dissolveHash(uvec2(gl_FragCoord.xy) + uvec2(7u), seed ^ 0x85ebca6bu) - 0.5);
    }
#endif
    outColor = vec4(colour, base.a * pc.opacity);
}
)GLSL";

std::vector<uint8_t> readFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("无人机：打不开 " + path);
    }
    const std::streamsize size = file.tellg();
    file.seekg(0);
    std::vector<uint8_t> bytes(static_cast<size_t>(std::max<std::streamsize>(size, 0)));
    if (size > 0) {
        file.read(reinterpret_cast<char*>(bytes.data()), size);
    }
    if (!file && size > 0) {
        throw std::runtime_error("无人机：读不完 " + path);
    }
    return bytes;
}

std::string baseNameOf(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string directoryOf(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? std::string() : path.substr(0, slash);
}

float smoothstep(float low, float high, float x) {
    const float t = std::clamp((x - low) / (high - low), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

using Vertex = O5MMeshResource::Vertex;

Vertex flatVertex(const glm::vec3& position) {
    // 一块平的桨叶：法线朝 +z（转轴），没有切线（第四个分量 0），白色，UV 都在 0
    Vertex v{};
    v.m_pos = position;
    v.m_color = glm::vec3(1.0f);
    v.m_norm = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
    v.m_tangent = glm::vec3(1.0f, 0.0f, 0.0f);
    v.m_texCoord = glm::vec2(0.0f);
    return v;
}

} // namespace

namespace drone {

Light defaultLight(const glm::dmat4& cameraC2w) {
    Light light;
    // 相机的坐标里（x 右、y 下、z 前）：左、上、相机的背后
    const glm::dvec3 inCamera = glm::normalize(glm::dvec3(-0.5, -0.55, -0.67));
    light.toSun = glm::vec3(glm::normalize(glm::dmat3(cameraC2w) * inCamera));
    light.sun = glm::vec3(2.4f, 2.30f, 2.16f);
    light.ambient = glm::vec3(0.208f, 0.229f, 0.26f);
    return light;
}

namespace {

double chi(double p) {
    return p > 0.0 ? 1.0 : 0.0;
}

double ggxLambda(double nDotS, double alpha) {
    nDotS = std::clamp(nDotS, 1e-4, 1.0 - 1e-4);
    const double a = nDotS / (alpha * std::sqrt(1.0 - nDotS * nDotS));
    return (std::sqrt(1.0 + 1.0 / (a * a)) - 1.0) / 2.0;
}

double geometrySmith(double nDotV, double nDotL, double roughness) {
    return chi(nDotV) * chi(nDotL) /
           (1.0 + ggxLambda(nDotL, roughness * roughness) + ggxLambda(nDotV, roughness * roughness));
}

double distributionGGX(double nDotH, double alpha) {
    const double tmp = nDotH * nDotH * (alpha * alpha - 1.0) + 1.0;
    return chi(nDotH) * alpha * alpha / (kPi * tmp * tmp);
}

glm::dvec3 fresnelSchlick(double vDotH, const glm::dvec3& f0) {
    const double t = 1.0 - std::max(vDotH, 0.0);
    return f0 + (glm::dvec3(1.0) - f0) * (t * t * t * t * t);
}

} // namespace

// 环境镜面的 BRDF（Karis 的移动端近似）：着色器里的 envBRDFApprox 同一条式子。f0 是 vec3，返回它乘缩放加偏置
glm::dvec3 envBrdfApprox(const glm::dvec3& f0, double roughness, double noV) {
    const glm::dvec4 c0(-1.0, -0.0275, -0.572, 0.022);
    const glm::dvec4 c1(1.0, 0.0425, 1.04, -0.04);
    const glm::dvec4 r = roughness * c0 + c1;
    const double a004 = std::min(r.x * r.x, std::exp2(-9.28 * noV)) * r.x + r.y;
    const glm::dvec2 ab(-1.04 * a004 + r.z, 1.04 * a004 + r.w);
    return f0 * ab.x + ab.y;
}

glm::dvec3 shade(const Surface& surface, const glm::dvec3& toSun, const glm::dvec3& sun,
                 const glm::dvec3& ambient, const glm::dmat3& env1, const light::SpecCube* envCube) {
    const glm::dvec3 n = glm::normalize(surface.normal);
    const glm::dvec3 v = glm::normalize(surface.view);
    const glm::dvec3 l = glm::normalize(toSun);
    const double roughness = std::clamp(surface.roughness, kMinRoughness, 1.0);
    const double nDotL = glm::dot(n, l);
    glm::dvec3 lo(0.0);
    if (nDotL > 0.0) {
        const glm::dvec3 h = glm::normalize(l + v);
        const double nDotH = glm::dot(h, n);
        const double nDotV = std::max(glm::dot(n, v), 1e-4);
        const double nDotLc = std::max(nDotL, 1e-4);
        const double vDotH = glm::dot(v, h);
        const glm::dvec3 f0 = glm::mix(glm::dvec3(0.04), surface.albedo, surface.metallic);
        const glm::dvec3 f = fresnelSchlick(vDotH, f0);
        const glm::dvec3 spec = f * (geometrySmith(nDotV, nDotLc, roughness) *
                                     distributionGGX(nDotH, roughness * roughness) / (4.0 * nDotLc * nDotV));
        const glm::dvec3 diff = (glm::dvec3(1.0) - f) * (1.0 - surface.metallic) * surface.albedo / kPi;
        lo += (spec + diff) * sun * nDotL;
    }
    const glm::dvec3 env = glm::max(ambient + env1 * n, glm::dvec3(0.0));
    glm::dvec3 colour = lo + surface.albedo * (1.0 - surface.metallic) * env * surface.ao + surface.emissive;
    if (envCube != nullptr) {
        // 镜面环境光（C22）：持久立方图按反射方向采、粗糙度取 lod（六级，lod = 粗糙度 × 5），BRDF 用
        // envBrdfApprox——和着色器里同一条式子、同一个顺序
        const glm::vec3 reflected = glm::vec3(glm::reflect(-v, n));
        const glm::vec3 pre = envCube->sample(reflected, static_cast<float>(roughness * (light::SpecCube::kLevels - 1)));
        const glm::dvec3 f0 = glm::mix(glm::dvec3(0.04), surface.albedo, surface.metallic);
        colour += glm::dvec3(pre) * envBrdfApprox(f0, roughness, std::max(glm::dot(n, v), 0.0)) * surface.ao;
    }
    return colour;
}

Surface knobbed(const Surface& s, double metallicBoost, double roughnessScale) {
    Surface out = s;
    out.metallic = std::clamp(s.metallic + metallicBoost, 0.0, 1.0);
    out.roughness = std::clamp(s.roughness * roughnessScale, kMinRoughness, 1.0);
    return out;
}

// float32 → binary16：环境光的量级（0 到 10 上下），下溢到 0、溢出到 inf 都到不了；尾数截断（不按最近偶数
// 舍入），误差在 1/2048 以内，8 位的目标图上看不出来
uint16_t floatToHalf(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFF) - 127 + 15;
    if (exponent <= 0) {
        return sign;
    }
    if (exponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (exponent << 10) | ((bits & 0x007FFFFFu) >> 13));
}

float dissolveHash(uint32_t x, uint32_t y, uint32_t seed) {
    uint32_t h = x * 1973u + y * 9277u + seed * 26699u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= h >> 16u;
    return static_cast<float>(h & 0xFFFFFFu) / 16777216.0f;
}

namespace {

float dissolveLattice(glm::vec2 p, uint32_t seed) {
    glm::vec2 f = p - glm::floor(p);
    f = f * f * (glm::vec2(3.0f) - 2.0f * f);
    const glm::ivec2 c(p);
    const float a = dissolveHash(static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y), seed);
    const float b = dissolveHash(static_cast<uint32_t>(c.x + 1), static_cast<uint32_t>(c.y), seed);
    const float d = dissolveHash(static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y + 1), seed);
    const float e = dissolveHash(static_cast<uint32_t>(c.x + 1), static_cast<uint32_t>(c.y + 1), seed);
    return glm::mix(glm::mix(a, b, f.x), glm::mix(d, e, f.x), f.y);
}

float dissolveSuscept(float amount, float facing, float thin, float topness) {
    return std::min(amount * (dissolveEdge(facing, topness) + thin), 1.0f);
}

} // namespace

float dissolveNoise(glm::vec2 pixel, float cellPx, uint32_t seed) {
    const glm::vec2 p = pixel / cellPx;
    return 0.65f * dissolveLattice(p, seed) + 0.35f * dissolveLattice(p * 2.7f + glm::vec2(17.3f), seed ^ 0x9e3779b9u);
}

float dissolveEdge(float facing, float topness) {
    const float t = std::clamp((1.0f - facing - 0.35f) / 0.6f, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t) * (1.0f - 0.7f * topness);
}

float dissolveCoverage(float amount, float facing, float thin, float noise, float topness) {
    return 1.0f - dissolveSuscept(amount, facing, thin, topness) * (0.2f + 0.8f * noise);
}

float dissolveGrain(float grain, float amount, float facing, float thin, uint32_t x, uint32_t y, uint32_t seed, float topness) {
    const float scale = grain * (0.35f + 0.65f * dissolveSuscept(amount, facing, thin, topness) / amount);
    return 1.0f + scale * (dissolveHash(x + 7u, y + 7u, seed ^ 0x85ebca6bu) - 0.5f);
}

Light lightFrom(const light::Estimate& e) {
    Light light;
    const double length = glm::length(e.sunCentroid);
    // 没有亮斑时方向保持上一回的（着色器里 normalize(0) 是 NaN）：强度是 0，方向不影响结果
    light.toSun = length > 1e-9 ? glm::vec3(e.sunCentroid / length) : glm::vec3(0.0f, 0.0f, 1.0f);
    light.sun = glm::vec3(e.sunColour * e.sunStrength);
    light.ambient = glm::vec3(e.env0);
    light.env1 = glm::mat3(e.env1);
    return light;
}

double srgbToLinear(double code) {
    return code <= 0.04045 ? code / 12.92 : std::pow((code + 0.055) / 1.055, 2.4);
}

double linearToSrgb(double linear) {
    return linear <= 0.0031308 ? linear * 12.92 : 1.055 * std::pow(linear, 1.0 / 2.4) - 0.055;
}

namespace {

// 节点的名字像不像桨：带 prop（propeller、props）或 rotor，不分大小写
bool looksLikeProp(const std::string& name) {
    std::string lower;
    lower.reserve(name.size());
    for (const char c : name) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return lower.find("prop") != std::string::npos || lower.find("rotor") != std::string::npos;
}

} // namespace

PropPivot findPropPivot(const std::vector<O5MModelNode>& nodes, int32_t partRow, const glm::dvec4& sphere) {
    PropPivot found;
    if (partRow < 0 || static_cast<size_t>(partRow) >= nodes.size() || !(sphere.w > 0.0)) {
        return found;
    }
    const glm::dvec3 centre(sphere);
    // toPivot：部件的坐标 → 当前候选节点的坐标，是从候选节点往下到部件的各节局部变换的积。从部件自己开始（单位矩阵），
    // 每往上一级，把下面那一节的局部变换乘在左边。部件的包围球顺着它换到候选节点的坐标里
    glm::dmat4 toPivot(1.0);
    for (size_t steps = 0; partRow >= 0 && steps <= nodes.size(); ++steps) {
        const O5MModelNode& node = nodes[static_cast<size_t>(partRow)];
        const glm::dvec3 centreInPivot = glm::dvec3(toPivot * glm::dvec4(centre, 1.0));
        const double radiusInPivot = static_cast<double>(sphere.w) * glm::length(glm::dvec3(toPivot[0]));
        if (radiusInPivot > 0.0 && glm::length(centreInPivot) <= kPivotCentreTolerance * radiusInPivot &&
            looksLikeProp(node.name)) {
            found.row = partRow;
            found.toPivot = toPivot;
            return found;
        }
        toPivot = glm::dmat4(node.localTransform) * toPivot;
        partRow = node.parent;
    }
    return found;
}

int motorAt(const glm::dvec3& positionInBody) {
    const bool front = positionInBody.x >= 0.0;
    const bool left = positionInBody.y >= 0.0;
    return left ? (front ? 3 : 2) : (front ? 0 : 1);
}

std::array<double, 4> advancePropAngle(const std::array<double, 4>& angle, const std::array<double, 4>& motors,
                                       double dt) {
    // 顺时针的电机（0、2）从上往下看往顺时针转，绕机体 +z 的转角是负的，和反扭矩一致（flight::torqueFromThrust 里它们
    // 给正的偏航力矩）。C18 起自己画的桨是反的，12 月 15 日改。转角对 2π 取余，飞久了也不丢有效数字
    std::array<double, 4> out{};
    for (size_t i = 0; i < 4; ++i) {
        const double turned = angle[i] + (i % 2 == 0 ? -1.0 : 1.0) * std::clamp(motors[i], 0.0, 1.0) * kSpinRadPerSec * dt;
        out[i] = turned - 2.0 * kPi * std::floor((turned + kPi) / (2.0 * kPi));
    }
    return out;
}

} // namespace drone

Drone::Drone(O5MDevice& device, const drone::ModelOptions& model, const drone::Propellers& props,
             uint32_t frameSlots, const drone::Dissolve& dissolve)
    : m_device(device),
      m_vs("penelopeia_drone.vert", vk::ShaderStageFlagBits::eVertex, device),
      m_fs("penelopeia_drone.frag", vk::ShaderStageFlagBits::eFragment, device),
      m_fsDissolve("penelopeia_drone_dissolve.frag", vk::ShaderStageFlagBits::eFragment, device),
      m_descriptors(device),
      m_dissolve(dissolve) {
    if (frameSlots == 0) {
        throw std::invalid_argument("Drone：帧槽数不能是 0");
    }
    if (model.upAxis != 'y' && model.upAxis != 'Y' && model.upAxis != 'z' && model.upAxis != 'Z') {
        throw std::invalid_argument("Drone：模型的竖直轴只能是 y 或 z");
    }
    m_vs.setData(const_cast<char*>(kVert), std::strlen(kVert) + 1);
    m_fs.setData(const_cast<char*>(kFrag), std::strlen(kFrag) + 1);
    m_vs.load();
    m_fs.load();
    // 带溶解噪声的那一份：同一份源码，在 #version 后面加一行 #define。强度是 0 时不编，走原来的那一份
    std::string dissolveSource(kFrag);
    if (m_dissolve.amount > 0.0) {
        const std::string version = "#version 450\n";
        const size_t at = dissolveSource.find(version);
        if (at == std::string::npos) {
            throw std::runtime_error("无人机：片元着色器的开头不是 #version 450");
        }
        dissolveSource.insert(at + version.size(), "#define PENELOPEIA_DISSOLVE 1\n");
        m_fsDissolve.setData(const_cast<char*>(dissolveSource.c_str()), dissolveSource.size() + 1);
        m_fsDissolve.load();
    }

    vk::SamplerCreateInfo samplerInfo;
    samplerInfo.setMagFilter(vk::Filter::eLinear)
        .setMinFilter(vk::Filter::eLinear)
        .setMipmapMode(vk::SamplerMipmapMode::eLinear)
        .setAddressModeU(vk::SamplerAddressMode::eRepeat)
        .setAddressModeV(vk::SamplerAddressMode::eRepeat)
        .setAddressModeW(vk::SamplerAddressMode::eRepeat)
        .setMinLod(0.0f)
        .setMaxLod(0.0f);                       // 贴图只有一级，不生成 mip
    m_sampler = vk::raii::Sampler(device.getDevice(), samplerInfo);

    // ---- 读模型 ----
    m_info.name = baseNameOf(model.path);
    const std::vector<uint8_t> bytes = readFile(model.path);
    m_asset = O5MModelAsset::importGLB(device, "drone", bytes, directoryOf(model.path));

    glm::dvec3 lower(std::numeric_limits<double>::max());
    glm::dvec3 upper(std::numeric_limits<double>::lowest());
    std::unordered_map<const O5MMaterialResource*, uint32_t> materialOf;
    // 模型自己的桨：每个绘制项挂在哪个枢轴下（节点表里的序号，-1 是不在桨上）
    const std::vector<O5MModelNode> nodeTable(m_asset.nodes().begin(), m_asset.nodes().end());
    std::vector<double> itemRadius;                 // 每个绘制项：包围球的半径（模型的坐标）
    std::vector<std::pair<glm::vec3, glm::vec3>> itemBounds;   // 每个绘制项：网格的包围盒（网格自己的坐标）
    for (const O5MModelPart& part : m_asset.parts()) {
        const O5MMeshResource& mesh = *part.mesh;
        const glm::dmat4 world(part.worldTransform);
        const glm::vec3 meshMin = mesh.getBoundsMin();
        const glm::vec3 meshMax = mesh.getBoundsMax();
        for (int c = 0; c < 8; ++c) {
            const glm::dvec3 corner(c & 1 ? meshMax.x : meshMin.x, c & 2 ? meshMax.y : meshMin.y,
                                    c & 4 ? meshMax.z : meshMin.z);
            const glm::dvec3 p = world * glm::dvec4(corner, 1.0);
            lower = glm::min(lower, p);
            upper = glm::max(upper, p);
        }
        const glm::dvec4 sphere(mesh.getBoundsSphere());
        const double radiusModel = sphere.w * glm::length(glm::dvec3(world[0]));
        const drone::PropPivot pivot = model.modelProps ? drone::findPropPivot(nodeTable, part.node, sphere)
                                                        : drone::PropPivot{};
        for (const O5MMeshResource::SubMesh& sub : mesh.getSubMeshes()) {
            if (sub.indexCount == 0 || !sub.material) {
                continue;
            }
            DrawItem item;
            item.vertices = mesh.getVertexBuffer();
            item.indices = mesh.getIndexBuffer();
            item.firstIndex = sub.firstIndex;
            item.indexCount = sub.indexCount;
            item.model = glm::mat4(world);
            auto found = materialOf.find(sub.material.get());
            if (found == materialOf.end()) {
                found = materialOf.emplace(sub.material.get(), addModelMaterial(sub.material)).first;
            }
            item.material = found->second;
            item.pivot = pivot.row;
            item.pivotLocal = glm::mat4(pivot.toPivot);
            item.thin = pivot.row >= 0 ? 1.0f : 0.0f;      // 溶解噪声：模型自己的桨是细的
            m_model.push_back(item);
            itemRadius.push_back(radiusModel);
            itemBounds.emplace_back(meshMin, meshMax);
            m_info.triangles += sub.indexCount / 3;
        }
        ++m_info.parts;
    }
    m_info.materials = m_materials.size();
    m_info.textures = m_asset.textures().size();

    // ---- 模型自己的桨：归并枢轴（这时绘制项还在模型的坐标里）----
    // 每个枢轴：节点的世界变换（模型的坐标）从它下面随便哪个部件拿（部件的世界变换乘 toPivot 的逆），转轴取它三根局部轴里
    // 最接近模型竖直轴的那一根、再掰成朝上；半径取它下面部件的包围球里最大的；桨盘放在桨沿转轴最高的地方再抬半毫米
    // （桨未必在枢轴的原点上，也不一定在它的哪一侧）
    std::vector<glm::dmat4> pivotWorlds;
    std::vector<int32_t> pivotRows;                 // 每个枢轴的节点在表里的序号
    {
        const bool zUp = model.upAxis == 'z' || model.upAxis == 'Z';
        const glm::dvec3 modelUp = zUp ? glm::dvec3(0.0, 0.0, 1.0) : glm::dvec3(0.0, 1.0, 0.0);
        for (DrawItem& item : m_model) {
            if (item.pivot < 0) {
                continue;
            }
            size_t p = 0;
            while (p < pivotRows.size() && pivotRows[p] != item.pivot) {
                ++p;
            }
            if (p == pivotRows.size()) {
                pivotWorlds.push_back(glm::dmat4(item.model) * glm::inverse(glm::dmat4(item.pivotLocal)));
                pivotRows.push_back(item.pivot);
                m_pivots.push_back(Pivot{});
                const glm::dmat4& pivotWorld = pivotWorlds.back();
                const glm::dmat3 rotation(pivotWorld);
                int best = 0;
                double bestAlong = 0.0;
                for (int a = 0; a < 3; ++a) {
                    const double along = glm::dot(glm::normalize(glm::dvec3(rotation[a])), modelUp);
                    if (a == 0 || std::abs(along) > std::abs(bestAlong)) {
                        best = a;
                        bestAlong = along;
                    }
                }
                glm::dvec3 axis(0.0);
                axis[best] = bestAlong < 0.0 ? -1.0 : 1.0;
                m_pivots.back().axis = axis;
            }
            item.pivot = static_cast<int32_t>(p);
        }
        for (size_t i = 0; i < m_model.size(); ++i) {
            if (m_model[i].pivot < 0) {
                continue;
            }
            Pivot& pivot = m_pivots[static_cast<size_t>(m_model[i].pivot)];
            pivot.radius = std::max(pivot.radius, itemRadius[i]);
            // 包围盒的八个角换到枢轴的坐标里，沿转轴最高的那一个，再乘上枢轴自己的缩放换成模型的坐标（缩放可以挂在枢轴
            // 上面：Inspire 2 的根节点上是 0.017，枢轴的坐标里桨的半径是 42，模型里是 0.69）
            const glm::dmat4 toPivot(m_model[i].pivotLocal);
            const glm::dmat4& pivotWorld = pivotWorlds[static_cast<size_t>(m_model[i].pivot)];
            const double pivotScale = glm::length(glm::dvec3(pivotWorld[0]));
            for (int c = 0; c < 8; ++c) {
                const glm::dvec3 corner(c & 1 ? itemBounds[i].second.x : itemBounds[i].first.x,
                                        c & 2 ? itemBounds[i].second.y : itemBounds[i].first.y,
                                        c & 4 ? itemBounds[i].second.z : itemBounds[i].first.z);
                pivot.discOffset = std::max(pivot.discOffset,
                                            glm::dot(pivot.axis, glm::dvec3(toPivot * glm::dvec4(corner, 1.0))) * pivotScale);
            }
        }
    }

    // 不透明的排在前面、半透明的在后面（桨盘最后画）
    std::stable_partition(m_model.begin(), m_model.end(), [this](const DrawItem& item) {
        return !m_materials[item.material].blend;
    });

    // ---- 摆到机体上 ----
    // 模型的坐标 → 机体：缩放，把包围盒的中心挪到原点，绕竖直轴转 yawDeg，z 向上的先换成 y 向上，最后把 glTF 的轴
    // （+z 前、+x 左、+y 上）换成机体的（+x 前、+y 左、+z 上）。模型是右手系，机体也是，换法是个旋转（行列式是 1）。
    glm::dmat4 fit(1.0);
    if (!m_model.empty()) {
        m_info.boundsMin = glm::vec3(lower);
        m_info.boundsMax = glm::vec3(upper);
        const bool zUp = model.upAxis == 'z' || model.upAxis == 'Z';
        glm::dvec3 center(0.0);
        double scale = 1.0;
        if (model.sizeMeters > 0.0) {
            const double horizontal = zUp ? std::max(upper.x - lower.x, upper.y - lower.y)
                                          : std::max(upper.x - lower.x, upper.z - lower.z);
            scale = horizontal > 1e-9 ? model.sizeMeters / horizontal : 1.0;
            center = (lower + upper) * 0.5;
        }
        m_info.scale = static_cast<float>(scale);
        // (x, y, z) → (x, z, −y)：模型自己的 z 向上时
        const glm::dmat4 fixUp = zUp
            ? glm::dmat4(glm::dvec4(1.0, 0.0, 0.0, 0.0), glm::dvec4(0.0, 0.0, -1.0, 0.0),
                         glm::dvec4(0.0, 1.0, 0.0, 0.0), glm::dvec4(0.0, 0.0, 0.0, 1.0))
            : glm::dmat4(1.0);
        const glm::dmat4 axes(glm::dvec4(0.0, 1.0, 0.0, 0.0), glm::dvec4(0.0, 0.0, 1.0, 0.0),
                              glm::dvec4(1.0, 0.0, 0.0, 0.0), glm::dvec4(0.0, 0.0, 0.0, 1.0));
        fit = axes * fixUp * glm::rotate(glm::dmat4(1.0), glm::radians(model.yawDeg), glm::dvec3(0.0, 1.0, 0.0)) *
              glm::scale(glm::dmat4(1.0), glm::dvec3(scale)) * glm::translate(glm::dmat4(1.0), -center);
        glm::dvec3 fittedLower(std::numeric_limits<double>::max());
        glm::dvec3 fittedUpper(std::numeric_limits<double>::lowest());
        for (int c = 0; c < 8; ++c) {
            const glm::dvec3 corner(c & 1 ? upper.x : lower.x, c & 2 ? upper.y : lower.y, c & 4 ? upper.z : lower.z);
            const glm::dvec3 p = fit * glm::dvec4(corner, 1.0);
            fittedLower = glm::min(fittedLower, p);
            fittedUpper = glm::max(fittedUpper, p);
        }
        m_info.sizeMeters = glm::vec3(fittedUpper - fittedLower);
        for (DrawItem& item : m_model) {
            item.model = glm::mat4(fit) * item.model;
        }
        // 枢轴换到机体里：位置、桨盘的坐标（z 是转轴在机体里的方向）、米制的半径和桨盘的位置、对到的电机
        for (size_t p = 0; p < m_pivots.size(); ++p) {
            Pivot& pivot = m_pivots[p];
            const glm::dmat4 inBody = fit * pivotWorlds[p];
            pivot.position = glm::dvec3(inBody[3]);
            const glm::dvec3 axisBody = glm::normalize(glm::dmat3(inBody) * pivot.axis);
            glm::dvec3 u = std::abs(axisBody.z) < 0.9 ? glm::dvec3(0.0, 0.0, 1.0) : glm::dvec3(1.0, 0.0, 0.0);
            u = glm::normalize(u - axisBody * glm::dot(u, axisBody));
            pivot.frame = glm::dmat3(u, glm::cross(axisBody, u), axisBody);
            pivot.radius *= scale;
            pivot.discOffset *= scale;
            pivot.motor = drone::motorAt(pivot.position);
            drone::PivotInfo info;
            info.name = nodeTable[static_cast<size_t>(pivotRows[p])].name;
            info.motor = pivot.motor;
            info.position = glm::vec3(pivot.position);
            info.radius = static_cast<float>(pivot.radius);
            info.discOffset = static_cast<float>(pivot.discOffset);
            info.tiltDeg = static_cast<float>(glm::degrees(std::acos(std::clamp(axisBody.z, -1.0, 1.0))));
            m_info.pivots.push_back(info);
        }
        for (DrawItem& item : m_model) {
            if (item.pivot >= 0) {
                item.pivotBase = glm::mat4(fit * pivotWorlds[static_cast<size_t>(item.pivot)]);
            }
        }
    }

    // ---- 桨的几何 ----
    // 模型自己有桨（认出了枢轴、桨也开着）：转它的，只建桨盘。没有：C18 的做法，自己生成桨叶和桨盘。--no-props 什么都不建
    const bool generated = props.enabled && props.radius > 0.0 && props.armDistance > 0.0;
    m_modelProps = !m_pivots.empty() && props.enabled;
    if (generated && m_pivots.empty()) {
        // 电机的位置（机体系，米）：0 右前（顺时针）、1 右后（逆时针）、2 左后（顺时针）、3 左前（逆时针），和
        // flight::torqueFromThrust 的布局一样
        const double d = props.armDistance;
        m_motorPositions = {
            glm::dvec3(d, -d, 0.0), glm::dvec3(-d, -d, 0.0), glm::dvec3(-d, d, 0.0), glm::dvec3(d, d, 0.0),
        };
        m_propRadius = props.radius;
        buildPropGeometry(true);
    } else if (m_modelProps) {
        buildPropGeometry(false);
    }

    // ---- 描述符的布局、默认的贴图 ----
    m_frameLayout = m_descriptors.createLayout(DescriptorSetLayoutDesc{ {
        BindingDesc{ .binding = 0, .type = vk::DescriptorType::eUniformBuffer,
                      .stages = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment },
        BindingDesc{ .binding = 1, .type = vk::DescriptorType::eCombinedImageSampler,
                      .stages = vk::ShaderStageFlagBits::eFragment },          // 镜面环境光（C22）的立方图
    } });
    m_materialsLayout = m_descriptors.createLayout(DescriptorSetLayoutDesc{ {
        BindingDesc{ .binding = 0, .type = vk::DescriptorType::eUniformBuffer,
                      .stages = vk::ShaderStageFlagBits::eFragment },
    } });
    m_texturesLayout = m_descriptors.createLayout(DescriptorSetLayoutDesc{ {
        BindingDesc{ .binding = 0, .type = vk::DescriptorType::eCombinedImageSampler, .stages = vk::ShaderStageFlagBits::eFragment },
        BindingDesc{ .binding = 1, .type = vk::DescriptorType::eCombinedImageSampler, .stages = vk::ShaderStageFlagBits::eFragment },
        BindingDesc{ .binding = 2, .type = vk::DescriptorType::eCombinedImageSampler, .stages = vk::ShaderStageFlagBits::eFragment },
        BindingDesc{ .binding = 3, .type = vk::DescriptorType::eCombinedImageSampler, .stages = vk::ShaderStageFlagBits::eFragment },
        BindingDesc{ .binding = 4, .type = vk::DescriptorType::eCombinedImageSampler, .stages = vk::ShaderStageFlagBits::eFragment },
    } });

    const auto makeSolid = [&device](vk::Format format, uint8_t r, uint8_t g, uint8_t b) {
        auto staging = device.createBuffer(4, vk::BufferUsageFlagBits::eTransferSrc,
                                           vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        const uint8_t rgba[4] = { r, g, b, 255 };
        void* mapped = staging.second.mapMemory(0, 4);
        std::memcpy(mapped, rgba, 4);
        staging.second.unmapMemory();
        auto image = device.createImage2D(format, vk::Extent2D{ 1, 1 }, 1, vk::ImageTiling::eOptimal,
                                          vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
                                          vk::MemoryPropertyFlagBits::eDeviceLocal);
        device.copyBufferToImage(staging.first, image.first, format, vk::Extent2D{ 1, 1 });
        return image;
    };
    // 白的 sRGB（基色、自发光缺了用它）、白的线性（金属度粗糙度、遮蔽）、平的法线
    m_defaultImages[0] = makeSolid(vk::Format::eR8G8B8A8Srgb, 255, 255, 255);
    m_defaultImages[1] = makeSolid(vk::Format::eR8G8B8A8Unorm, 255, 255, 255);
    m_defaultImages[2] = makeSolid(vk::Format::eR8G8B8A8Unorm, 128, 128, 255);
    m_defaultViews[0] = device.createImageView2D(*m_defaultImages[0].first, vk::Format::eR8G8B8A8Srgb);
    m_defaultViews[1] = device.createImageView2D(*m_defaultImages[1].first, vk::Format::eR8G8B8A8Unorm);
    m_defaultViews[2] = device.createImageView2D(*m_defaultImages[2].first, vk::Format::eR8G8B8A8Unorm);

    // ---- 每帧槽一份的相机和灯光 ----
    // 镜面环境光（C22）的立方图：RGBA16F、六级 mip（CPU 上盒滤波好的，按级拷）、常驻；上传缓冲 4 份轮着用
    m_envImage = device.createImageCube(vk::Format::eR16G16B16A16Sfloat, kEnvSize, kEnvLevels,
                                        vk::ImageTiling::eOptimal,
                                        vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
                                        vk::MemoryPropertyFlagBits::eDeviceLocal);
    m_envView = device.createImageViewCube(*m_envImage.first, vk::Format::eR16G16B16A16Sfloat, kEnvLevels);
    m_envSampler = vk::raii::Sampler(device.getDevice(), vk::SamplerCreateInfo{}
        .setMagFilter(vk::Filter::eLinear)
        .setMinFilter(vk::Filter::eLinear)
        .setMipmapMode(vk::SamplerMipmapMode::eLinear)
        .setAddressModeU(vk::SamplerAddressMode::eClampToEdge)
        .setAddressModeV(vk::SamplerAddressMode::eClampToEdge)
        .setAddressModeW(vk::SamplerAddressMode::eClampToEdge)
        .setMaxLod(static_cast<float>(kEnvLevels)));
    vk::DeviceSize envStagingBytes = 0;
    for (uint32_t l = 0; l < kEnvLevels; ++l) {
        envStagingBytes += 6ull * (kEnvSize >> l) * (kEnvSize >> l) * 8;      // RGBA16F 一个 texel 8 字节
    }
    for (uint32_t i = 0; i < kEnvStagingCount; ++i) {
        m_envStaging[i] = device.createBuffer(envStagingBytes, vk::BufferUsageFlagBits::eTransferSrc,
                                              vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        m_envMapped[i] = static_cast<uint8_t*>(m_envStaging[i].second.mapMemory(0, envStagingBytes));
    }

    const std::vector<DescriptorSet> frameSets = m_descriptors.allocate(m_frameLayout, frameSlots);
    for (uint32_t i = 0; i < frameSlots; ++i) {
        auto buffer = device.createBuffer(sizeof(FrameUniforms), vk::BufferUsageFlagBits::eUniformBuffer,
                                          vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        m_descriptors.writeBuffer(frameSets[i], 0, vk::DescriptorType::eUniformBuffer,
                                  BufferBinding{ .buffer = *buffer.first, .offset = 0, .size = sizeof(FrameUniforms) });
        m_descriptors.writeImage(frameSets[i], 1, vk::DescriptorType::eCombinedImageSampler,
                                 *m_envView, *m_envSampler);
        m_frameBuffers.push_back(std::move(buffer));
    }
    m_frameSets = frameSets;

    finalizeMaterials();

    // ---- 管线：单面/双面 × 不透明/半透明。合成通道带着深度附件开 rendering，管线都按深度格式建 ----
    for (uint32_t v = 0; v < static_cast<uint32_t>(Variant::kCount); ++v) {
        const bool twoSided = v == static_cast<uint32_t>(Variant::kDouble) || v == static_cast<uint32_t>(Variant::kBlendDouble);
        const bool blend = v >= static_cast<uint32_t>(Variant::kBlendSingle);
        O5MPipelineSpec spec;
        spec.colorFormats = { SceneTarget::kColorFormat };
        spec.colorBlends = { blend ? ColorBlend::Alpha : ColorBlend::Off };
        spec.depthStencilFormat = SceneTarget::kDepthFormat;
        spec.depthTestEnable = true;
        spec.depthWriteEnable = !blend;
        spec.depthCompareOp = vk::CompareOp::eLess;
        spec.vertexBindings = { vk::VertexInputBindingDescription(0, sizeof(O5MMeshResource::Vertex), vk::VertexInputRate::eVertex) };
        spec.vertexAttributes = {
            vk::VertexInputAttributeDescription(0, 0, vk::Format::eR32G32B32Sfloat, offsetof(O5MMeshResource::Vertex, m_pos)),
            vk::VertexInputAttributeDescription(1, 0, vk::Format::eR32G32B32A32Sfloat, offsetof(O5MMeshResource::Vertex, m_norm)),
            vk::VertexInputAttributeDescription(2, 0, vk::Format::eR32G32B32Sfloat, offsetof(O5MMeshResource::Vertex, m_tangent)),
            vk::VertexInputAttributeDescription(3, 0, vk::Format::eR32G32Sfloat, offsetof(O5MMeshResource::Vertex, m_texCoord)),
            vk::VertexInputAttributeDescription(4, 0, vk::Format::eR32G32B32Sfloat, offsetof(O5MMeshResource::Vertex, m_color)),
        };
        // glTF 的正面是从外面看逆时针（右手系）。模型到相机的坐标只经旋转，从相机看去还是逆时针；Vulkan 里
        // 逆时针是 COUNTER_CLOCKWISE（penelopeia_drone_test 的方板：设成 CLOCKWISE 时整块被当成背面剔掉）
        spec.cullMode = twoSided ? vk::CullModeFlagBits::eNone : vk::CullModeFlagBits::eBack;
        spec.frontFace = vk::FrontFace::eCounterClockwise;
        spec.setLayouts = { m_descriptors.getLayout(m_frameLayout), m_descriptors.getLayout(m_materialsLayout),
                            m_descriptors.getLayout(m_texturesLayout) };
        spec.pushConstants = { vk::PushConstantRange(vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
                                                     0, sizeof(DronePush)) };
        m_pipelines[v] = std::make_unique<O5MPipeline>(device, spec);
        m_pipelines[v]->createPipeline(m_vs.getShaderModule(), m_fs.getShaderModule());
        if (m_dissolve.amount > 0.0) {
            m_dissolvePipelines[v] = std::make_unique<O5MPipeline>(device, spec);
            m_dissolvePipelines[v]->createPipeline(m_vs.getShaderModule(), m_fsDissolve.getShaderModule());
        }
    }
}

uint32_t Drone::variantOf(const Material& material) {
    if (material.blend) {
        return material.doubleSided ? static_cast<uint32_t>(Variant::kBlendDouble) : static_cast<uint32_t>(Variant::kBlendSingle);
    }
    return material.doubleSided ? static_cast<uint32_t>(Variant::kDouble) : static_cast<uint32_t>(Variant::kSingle);
}

uint32_t Drone::addModelMaterial(const O5MResourceHandle<O5MMaterialResource>& source) {
    if (m_materials.size() >= kMaxMaterials) {
        throw std::runtime_error("无人机：材质超过 " + std::to_string(kMaxMaterials) + " 个");
    }
    Material material;
    material.params = source->getMaterialParams();
    const uint32_t flags = static_cast<uint32_t>(material.params.flags.x);
    material.doubleSided = (flags & O5MMaterialResource::kFlagDoubleSided) != 0;
    material.blend = ((flags & O5MMaterialResource::kAlphaModeMask) >> O5MMaterialResource::kAlphaModeShift) == 2;
    const O5MMaterialResource::TextureSlots& slots = source->getTextures();
    const std::array<const O5MTextureResource*, 5> textures{
        slots.baseColor.get(), slots.metallicRoughness.get(), slots.normal.get(), slots.occlusion.get(), slots.emissive.get(),
    };
    for (size_t i = 0; i < textures.size(); ++i) {
        material.views[i] = textures[i] != nullptr ? textures[i]->getImageView() : vk::ImageView{};
    }
    m_materials.push_back(std::move(material));
    return static_cast<uint32_t>(m_materials.size() - 1);
}

uint32_t Drone::addFlatMaterial(const glm::vec4& albedo, float metallic, float roughness, const glm::vec4& emissive,
                                bool doubleSided, bool blend) {
    if (m_materials.size() >= kMaxMaterials) {
        throw std::runtime_error("无人机：材质超过 " + std::to_string(kMaxMaterials) + " 个");
    }
    Material material;
    material.params.albedoFactor = albedo;
    material.params.mrFactor = glm::vec4(metallic, roughness, 0.0f, 0.0f);
    material.params.emissiveFactor = emissive;
    const uint32_t bits = (doubleSided ? 1u : 0u) | ((blend ? 2u : 0u) << O5MMaterialResource::kAlphaModeShift);
    material.params.flags = glm::vec4(static_cast<float>(bits), 0.5f, 1.0f, 1.0f);
    material.doubleSided = doubleSided;
    material.blend = blend;
    m_materials.push_back(std::move(material));
    return static_cast<uint32_t>(m_materials.size() - 1);
}

void Drone::buildPropGeometry(bool blades) {
    // 桨叶（blades 时）：两片，沿桨自己的 ±x，平的，双面，半径是 m_propRadius
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    if (blades) {
        const float r0 = 0.012f, r1 = static_cast<float>(m_propRadius);
        const float root = 0.013f, tip = 0.019f;
        const auto quad = [&vertices, &indices](glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d) {
            const uint32_t base = static_cast<uint32_t>(vertices.size());
            for (const glm::vec3& p : { a, b, c, d }) {
                vertices.push_back(flatVertex(p));
            }
            indices.insert(indices.end(), { base, base + 1, base + 2, base, base + 2, base + 3 });
        };
        quad(glm::vec3(r0, -root, 0.0f), glm::vec3(r1, -tip, 0.0f), glm::vec3(r1, tip, 0.0f), glm::vec3(r0, root, 0.0f));
        quad(glm::vec3(-r0, root, 0.0f), glm::vec3(-r1, tip, 0.0f), glm::vec3(-r1, -tip, 0.0f), glm::vec3(-r0, -root, 0.0f));
        m_bladeFirst = 0;
        m_bladeIndexCount = static_cast<uint32_t>(indices.size());
    }
    // 桨盘：单位半径的 32 边形的一片，平的 z = 0；record 时缩放到桨的半径、沿着转轴抬半毫米（盖在桨叶上面）
    constexpr int kSegments = 32;
    const uint32_t centre = static_cast<uint32_t>(vertices.size());
    vertices.push_back(flatVertex(glm::vec3(0.0f)));
    for (int i = 0; i < kSegments; ++i) {
        const float angle = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(kSegments);
        vertices.push_back(flatVertex(glm::vec3(std::cos(angle), std::sin(angle), 0.0f)));
    }
    m_discFirst = static_cast<uint32_t>(indices.size());
    for (int i = 0; i < kSegments; ++i) {
        const uint32_t a = centre + 1 + static_cast<uint32_t>(i);
        const uint32_t b = centre + 1 + static_cast<uint32_t>((i + 1) % kSegments);
        indices.insert(indices.end(), { centre, a, b });
    }
    m_discIndexCount = static_cast<uint32_t>(indices.size()) - m_discFirst;

    const vk::DeviceSize vertexBytes = vertices.size() * sizeof(Vertex);
    const vk::DeviceSize indexBytes = indices.size() * sizeof(uint32_t);
    const vk::MemoryPropertyFlags hostVisible = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
    m_propVertices = m_device.createBuffer(vertexBytes, vk::BufferUsageFlagBits::eVertexBuffer, hostVisible);
    m_propIndices = m_device.createBuffer(indexBytes, vk::BufferUsageFlagBits::eIndexBuffer, hostVisible);
    void* vertexMapped = m_propVertices.second.mapMemory(0, vertexBytes);
    std::memcpy(vertexMapped, vertices.data(), static_cast<size_t>(vertexBytes));
    m_propVertices.second.unmapMemory();
    void* indexMapped = m_propIndices.second.mapMemory(0, indexBytes);
    std::memcpy(indexMapped, indices.data(), static_cast<size_t>(indexBytes));
    m_propIndices.second.unmapMemory();

    if (blades) {
        m_bladeMaterial = addFlatMaterial(glm::vec4(0.05f, 0.05f, 0.055f, 1.0f), 0.0f, 0.55f, glm::vec4(0.0f, 0.0f, 0.0f, 1.0f), true, false);
    }
    m_discMaterial = addFlatMaterial(glm::vec4(0.30f, 0.30f, 0.32f, 1.0f), 0.0f, 0.8f, glm::vec4(0.0f, 0.0f, 0.0f, 1.0f), true, true);
    m_props = blades;
    m_discs = true;
}

void Drone::finalizeMaterials(void) {
    if (m_materials.empty()) {
        m_materials.push_back(Material{});      // 空模型也要有一张表
    }
    if (m_materials.size() > kMaxMaterials) {
        throw std::runtime_error("无人机：材质超过 " + std::to_string(kMaxMaterials) + " 个");
    }
    MaterialsUniforms table{};
    for (size_t i = 0; i < m_materials.size(); ++i) {
        const Material& m = m_materials[i];
        table.items[i] = MaterialUniforms{ m.params.albedoFactor, m.params.mrFactor, m.params.emissiveFactor, m.params.flags };
    }
    m_materialsBuffer = m_device.createBuffer(sizeof(MaterialsUniforms), vk::BufferUsageFlagBits::eUniformBuffer,
                                              vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    void* mapped = m_materialsBuffer.second.mapMemory(0, sizeof(MaterialsUniforms));
    std::memcpy(mapped, &table, sizeof(MaterialsUniforms));
    m_materialsBuffer.second.unmapMemory();
    m_materialsSet = m_descriptors.allocate(m_materialsLayout, 1).front();
    m_descriptors.writeBuffer(m_materialsSet, 0, vk::DescriptorType::eUniformBuffer,
                              BufferBinding{ .buffer = *m_materialsBuffer.first, .offset = 0, .size = sizeof(MaterialsUniforms) });

    // 每个材质一套贴图：有的用它自己的，没有的绑默认的
    const std::vector<DescriptorSet> sets = m_descriptors.allocate(m_texturesLayout, static_cast<uint32_t>(m_materials.size()));
    // 缺贴图时的默认：基色白（sRGB）、金属度粗糙度白、平的法线、遮蔽白、自发光白
    const std::array<vk::ImageView, 5> defaults{
        *m_defaultViews[0], *m_defaultViews[1], *m_defaultViews[2], *m_defaultViews[1], *m_defaultViews[0],
    };
    for (size_t i = 0; i < m_materials.size(); ++i) {
        m_materials[i].set = sets[i];
        for (uint32_t binding = 0; binding < 5; ++binding) {
            const vk::ImageView view = m_materials[i].views[binding] != vk::ImageView{}
                ? m_materials[i].views[binding] : defaults[binding];
            m_descriptors.writeImage(sets[i], binding, vk::DescriptorType::eCombinedImageSampler, view, *m_sampler);
        }
    }
}

void Drone::setFrame(size_t frameSlot, const glm::dmat4& cameraC2w, const cam::Intrinsics& intrinsics,
                     uint32_t drawWidth, uint32_t drawHeight, const drone::Light& light, uint32_t neuralFrame) {
    // 世界（基准）→ 相机：c2w 的旋转的转置，平移是 −(它乘相机的位置)。着色器里是“每一行点乘世界坐标”：
    // 世界 → 相机的第 i 行，就是 c2w 的旋转的第 i 列（GLM 按列存，[i] 取的是列）
    const glm::dmat3 c2wRotation(cameraC2w);
    const glm::dmat3 worldToCamera = glm::transpose(c2wRotation);
    const glm::dvec3 c(cameraC2w[3]);
    const glm::dvec3 t = -worldToCamera * c;
    const cam::Intrinsics k = cam::scaledTo(intrinsics, drawWidth, drawHeight);
    FrameUniforms frame;
    frame.r0 = glm::vec4(glm::vec3(c2wRotation[0]), static_cast<float>(t.x));
    frame.r1 = glm::vec4(glm::vec3(c2wRotation[1]), static_cast<float>(t.y));
    frame.r2 = glm::vec4(glm::vec3(c2wRotation[2]), static_cast<float>(t.z));
    frame.k = glm::vec4(static_cast<float>(k.fx), static_cast<float>(k.fy), static_cast<float>(k.cx), static_cast<float>(k.cy));
    frame.view = glm::vec4(static_cast<float>(drawWidth), static_cast<float>(drawHeight), static_cast<float>(kNear), 0.0f);
    frame.cameraPos = glm::vec4(glm::vec3(c), 0.0f);
    frame.toSun = glm::vec4(glm::normalize(light.toSun), 0.0f);
    frame.sun = glm::vec4(light.sun, 0.0f);
    frame.ambient = glm::vec4(light.ambient, 0.0f);
    frame.env1x = glm::vec4(light.env1[0], 0.0f);
    frame.env1y = glm::vec4(light.env1[1], 0.0f);
    frame.env1z = glm::vec4(light.env1[2], 0.0f);
    frame.metal = glm::vec4(m_metallicBoost, m_roughnessScale, m_envOn ? 1.0f : 0.0f,
                            static_cast<float>(kEnvLevels - 1));
    frame.dissolve = glm::vec4(static_cast<float>(m_dissolve.amount), static_cast<float>(neuralFrame), m_dissolve.grain, m_dissolve.cellPx);
    auto& buffer = m_frameBuffers[frameSlot % m_frameBuffers.size()];
    void* mapped = buffer.second.mapMemory(0, sizeof(FrameUniforms));
    std::memcpy(mapped, &frame, sizeof(FrameUniforms));
    buffer.second.unmapMemory();
}

void Drone::setSpecularEnv(const light::SpecCube& cube) {
    // float 的 vec3 拷成 half 的 RGBA16F：按级、按面排，和 recordEnvUpload 每一级的拷贝一一对应。
    // alpha 恒 1（采样只取 rgb）
    uint8_t* dst = m_envMapped[m_envNextStaging];
    for (uint32_t l = 0; l < kEnvLevels; ++l) {
        const uint32_t size = light::SpecCube::levelSize(static_cast<int>(l));
        for (int face = 0; face < 6; ++face) {
            const glm::vec3* src = cube.levels[l][face];
            for (uint32_t i = 0; i < size * size; ++i) {
                uint16_t* out = reinterpret_cast<uint16_t*>(dst);
                out[0] = drone::floatToHalf(src[i].r);
                out[1] = drone::floatToHalf(src[i].g);
                out[2] = drone::floatToHalf(src[i].b);
                out[3] = 0x3C00u;
                dst += 8;
            }
        }
    }
    m_envDirtyStaging = m_envNextStaging;
    m_envNextStaging = (m_envNextStaging + 1) % kEnvStagingCount;
    m_envDirty = true;
    m_envOn = true;
}

void Drone::recordEnvUpload(vk::raii::CommandBuffer& cmd) {
    if (!m_envDirty) {
        return;
    }
    m_envDirty = false;
    const vk::ImageSubresourceRange all(vk::ImageAspectFlagBits::eColor, 0, kEnvLevels, 0, 6);
    const vk::ImageMemoryBarrier toDst = vk::ImageMemoryBarrier{}
        .setSrcAccessMask(vk::AccessFlagBits{})
        .setDstAccessMask(vk::AccessFlagBits::eTransferWrite)
        .setOldLayout(vk::ImageLayout::eUndefined)
        .setNewLayout(vk::ImageLayout::eTransferDstOptimal)
        .setSrcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
        .setDstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
        .setImage(*m_envImage.first)
        .setSubresourceRange(all);
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eFragmentShader, vk::PipelineStageFlagBits::eTransfer,
                        vk::DependencyFlags{}, {}, {}, toDst);
    vk::DeviceSize offset = 0;
    for (uint32_t l = 0; l < kEnvLevels; ++l) {
        const uint32_t size = kEnvSize >> l;
        const vk::BufferImageCopy region = vk::BufferImageCopy{}
            .setBufferOffset(offset)
            .setBufferRowLength(0)           // 紧排：每一级 6 个面连续
            .setBufferImageHeight(0)
            .setImageSubresource(vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, l, 0, 6))
            .setImageOffset(vk::Offset3D{ 0, 0, 0 })
            .setImageExtent(vk::Extent3D{ size, size, 1 });
        cmd.copyBufferToImage(*m_envStaging[m_envDirtyStaging].first, *m_envImage.first,
                              vk::ImageLayout::eTransferDstOptimal, region);
        offset += 6ull * size * size * 8;
    }
    const vk::ImageMemoryBarrier toShader = vk::ImageMemoryBarrier{}
        .setSrcAccessMask(vk::AccessFlagBits::eTransferWrite)
        .setDstAccessMask(vk::AccessFlagBits::eShaderRead)
        .setOldLayout(vk::ImageLayout::eTransferDstOptimal)
        .setNewLayout(vk::ImageLayout::eShaderReadOnlyOptimal)
        .setSrcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
        .setDstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
        .setImage(*m_envImage.first)
        .setSubresourceRange(all);
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eFragmentShader,
                        vk::DependencyFlags{}, {}, {}, toShader);
}

void Drone::record(vk::raii::CommandBuffer& cmd, size_t frameSlot, const glm::dmat4& bodyToWorld,
                   double metresPerU, const std::array<double, 4>& motors, double flightT, bool dissolve) {
    if (m_model.empty() && !m_discs) {
        return;
    }
    // 溶解噪声：构造时没给强度（那一套管线是空的）就还是走原来的
    const std::array<std::unique_ptr<O5MPipeline>, static_cast<size_t>(Variant::kCount)>& pipelines =
        dissolve && m_dissolve.amount > 0.0 ? m_dissolvePipelines : m_pipelines;
    // 米 → u：模型矩阵的旋转部分乘上比例
    const float scale = static_cast<float>(1.0 / std::max(metresPerU, 1e-6));
    glm::mat4 body(bodyToWorld);
    for (int column = 0; column < 3; ++column) {
        body[static_cast<size_t>(column)] *= scale;
    }
    const DescriptorSet& frameSet = m_frameSets[frameSlot % m_frameSets.size()];
    const vk::ShaderStageFlags stages = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment;

    // 桨的转角按物理时钟积分；时钟倒退是重新起飞，归零
    if (m_flightStarted && flightT < m_lastFlightT) {
        m_propAngle.fill(0.0);
    }
    const double dt = m_flightStarted ? std::clamp(flightT - m_lastFlightT, 0.0, 0.1) : 0.0;
    m_lastFlightT = flightT;
    m_flightStarted = true;
    m_propAngle = drone::advancePropAngle(m_propAngle, motors, dt);

    // 模型的一个绘制项在基准里的矩阵。模型自己的桨绕枢轴转：枢轴节点转了，它下面的网格跟着走
    const auto matrixOf = [&](const DrawItem& item) {
        if (item.pivot < 0 || !m_modelProps) {
            return body * item.model;
        }
        const Pivot& pivot = m_pivots[static_cast<size_t>(item.pivot)];
        const glm::mat4 spin(glm::rotate(glm::dmat4(1.0), m_propAngle[static_cast<size_t>(pivot.motor)], pivot.axis));
        return body * item.pivotBase * spin * item.pivotLocal;
    };
    // 机体的竖直轴（机体系 z 向上）在基准里的方向：溶解噪声拿它分出朝上的面
    const glm::vec4 up(body[2]);
    const auto draw = [&](const DrawItem& item, const glm::mat4& matrix) {
        const Material& material = m_materials[item.material];
        O5MPipeline& pipeline = *pipelines[variantOf(material)];
        pipeline.bindPipeline(cmd);
        const std::array<vk::DescriptorSet, 3> sets{ frameSet.set, m_materialsSet.set, material.set.set };
        pipeline.bindDescriptorSets(cmd, 0, sets);
        cmd.bindVertexBuffers(0, item.vertices, vk::DeviceSize(0));
        cmd.bindIndexBuffer(item.indices, 0, vk::IndexType::eUint32);
        pipeline.pushConstant(cmd, stages, DronePush{ matrix, item.material, item.opacity, item.thin, up });
        cmd.drawIndexed(item.indexCount, 1, item.firstIndex, 0, 0);
    };

    // 不透明的先画，半透明的后画，桨盘最后
    for (const DrawItem& item : m_model) {
        if (!m_materials[item.material].blend) {
            draw(item, matrixOf(item));
        }
    }
    if (m_props) {
        for (size_t i = 0; i < 4; ++i) {
            const glm::dmat4 rotor = glm::translate(glm::dmat4(1.0), m_motorPositions[i]) *
                glm::rotate(glm::dmat4(1.0), m_propAngle[i], glm::dvec3(0.0, 0.0, 1.0));
            DrawItem blade;
            blade.vertices = *m_propVertices.first;
            blade.indices = *m_propIndices.first;
            blade.firstIndex = m_bladeFirst;
            blade.indexCount = m_bladeIndexCount;
            blade.material = m_bladeMaterial;
            blade.thin = 1.0f;                              // 溶解噪声：桨叶是细的
            draw(blade, body * glm::mat4(rotor));
        }
    }
    for (const DrawItem& item : m_model) {
        if (m_materials[item.material].blend) {
            draw(item, matrixOf(item));
        }
    }
    if (m_discs) {
        // 转快了桨叶在画面上闪，盖一片半透明的桨盘：单位半径的一片缩放到桨的半径，沿着转轴抬半毫米，盖在桨叶上面
        const auto disc = [&](const glm::dmat4& placement, double radius, size_t motor) {
            const float alpha = 0.30f * smoothstep(0.15f, 0.6f, static_cast<float>(motors[motor]));
            if (alpha < 0.01f) {
                return;
            }
            DrawItem disc;
            disc.vertices = *m_propVertices.first;
            disc.indices = *m_propIndices.first;
            disc.firstIndex = m_discFirst;
            disc.indexCount = m_discIndexCount;
            disc.model = glm::mat4(placement * glm::translate(glm::dmat4(1.0), glm::dvec3(0.0, 0.0, 0.0005)) *
                                   glm::scale(glm::dmat4(1.0), glm::dvec3(radius)));
            disc.material = m_discMaterial;
            disc.opacity = alpha;
            disc.thin = 0.3f;                              // 溶解噪声：桨盘也是细的，但它本来是半透明的，少溶一点
            draw(disc, body * disc.model);
        };
        if (m_props) {
            for (size_t i = 0; i < 4; ++i) {
                disc(glm::translate(glm::dmat4(1.0), m_motorPositions[i]), m_propRadius, i);
            }
        }
        if (m_modelProps) {
            // 模型自己的桨：盘在枢轴上，桨的平面不一定过枢轴的原点，放在桨沿转轴最高的地方
            for (const Pivot& pivot : m_pivots) {
                glm::dmat4 placement(pivot.frame);
                placement[3] = glm::dvec4(pivot.position + pivot.frame * glm::dvec3(0.0, 0.0, pivot.discOffset), 1.0);
                disc(placement, pivot.radius, static_cast<size_t>(std::max(pivot.motor, 0)));
            }
        }
    }
}
