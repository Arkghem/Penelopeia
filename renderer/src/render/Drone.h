#pragma once

// 无人机（C18）：客户端模拟的四旋翼画在神经背景上。模型是 glTF（o-5M 的 O5MModelAsset::importGLB 读进来），
// 着色是 Cook-Torrance（GGX 的法线分布、Smith 的遮蔽、Schlick 的菲涅耳），照上游的 shaders/pbr/pbr.glsl 抄，
// 带法线贴图、金属度粗糙度贴图、遮蔽贴图和自发光。
// 桨：模型自己带的桨认得出枢轴时转它自己的（12 月 15 日，findPropPivot），认不出时画自己生成的四个桨叶；
// 两种都在转快了时盖一片半透明的桨盘。
//
// 两层世界（书签分支 surveying-v3 里前景层的那几条，12 月 13 日在 MoltenVK 和 KosmicKrisp 上都验过）：
//   - 投影是针孔，和重投影同一条：像素 (u, v) = (fx·x/z + cx, fy·y/z + cy)，(x, y, z) 是相机坐标，OpenCV 的轴
//     （x 右、y 下、z 前）。内参按 832x464 给，画的时候按绘制区域缩放。让 w = z，深度是线性的 (z − 近平面)/z，
//     只在画出来的三维物体之间比远近。glTF 的正面是“从外面看逆时针”，模型到相机只经旋转，对应
//     VK_FRONT_FACE_COUNTER_CLOCKWISE（书签分支里前景层的结论是 CLOCKWISE，那边把模型摆进世界时翻了一次 y）。
//   - 无人机按“背景此刻对应的相机”投影（cam::backgroundCamera）：这一拍重投影了，背景是玩家此刻的朝向；
//     没重投影就是上屏那一帧的朝向。位置都取玩家此刻的。取错了，转向时机体和背景朝相反的方向错开。
//   - 机体的位姿在飞行的世界系里（flight/，米）。调用方把它换到上屏那一帧所属那一轮的基准里（u）再交进来：
//     相机在那一轮基准里的位姿（cam::poseView 的 cameraInBase）· 相机在飞行世界系里的位姿的逆 · 机体在飞行
//     世界系里的位姿。
//   - 颜色是线性的，画进 RGBA16F 的场景图（render/SceneTarget.h）。
//
// 溶解噪声（C21）：开着时（drone::Dissolve 的强度大于 0）无人机的片元按像素和上屏的神经帧做哈希丢弃，轮廓附近和细的
// 部分（桨叶、桨盘、模型自己的桨）留下来的少，机体内部是实的；表面再乘一层颗粒。噪声的种子是上屏的神经帧的序号，
// 一张神经帧换一次。关着时用原来的片元着色器（kFrag 不带 PENELOPEIA_DISSOLVE 的那一份），逐字节不变；开着时另编一份。
//
// 着色的式子在片元着色器（Drone.cpp）和下面的 CPU 版（drone::shade）里各一份，改一处要改另一处；
// penelopeia_drone_test 拿已知的法线和灯光把两边对拍。

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>
#include <glm/glm.hpp>

#include "RHI/O5MDescriptorAllocator.h"
#include "RHI/O5MDevice.h"
#include "RHI/O5MPipeline.h"
#include "Resources/O5MMaterialResource.h"
#include "Resources/O5MMeshResource.h"
#include "Resources/O5MModelAsset.h"
#include "Resources/O5MTextureResource.h"
#include "Resources/O5MShaderResource.h"
#include "camera/Reproject.h"
#include "light/ImageLight.h"

namespace drone {

// 模型怎么摆到机体上
struct ModelOptions {
    std::string path;             // .glb
    // 模型画多大：包围盒在水平方向（机体的前后和左右）最长的一边缩放到它。不大于 0 时用模型原来的尺寸和位置
    double sizeMeters = 0.30;
    double yawDeg = 0.0;          // 先绕模型的竖直轴转多少度（机头不朝模型 +z 的）
    char upAxis = 'y';            // 模型的竖直轴：y（glTF 的规定）或 z（按 Blender 的坐标导出、没换成 y 向上的）
    // 模型自己带的桨（认得出枢轴的）跟着电机转，这时不再画自己生成的桨叶（12 月 15 日）。false 回到 C18 的做法：--no-model-props，对照
    bool modelProps = true;
};

// 桨叶的几何按飞行的参数来（flight::armDistance、flight::Params 的 propRadius）。模型自己带桨、认得出枢轴时，
// 转的是模型自己的桨，这里只留桨盘（盖在模型的枢轴上，半径取模型的）；--no-props 连桨盘也不画、模型的桨也不转
struct Propellers {
    bool enabled = true;
    double armDistance = 0.0;     // 米，电机到重心的力臂
    double radius = 0.0;          // 米，桨的半径
};

// 溶解噪声（C21）：无人机的片元按像素和上屏的神经帧做哈希丢弃，轮廓附近和细的部分覆盖率低，机体内部实心；表面乘一层颗粒。
// 强度是 0 时走原来的片元着色器，逐字节不变
struct Dissolve {
    double amount = 0.0;         // 强度，0 到 1（--dissolve）
    float grain = 0.12f;         // 颗粒的幅度（--dissolve-grain）：亮度乘上 1 + 颗粒 × (哈希 − 0.5) × 一个 0.35 到 1 的系数
    float cellPx = 5.0f;         // 噪声的格子，目标图的像素（--dissolve-cell）
};

// 溶解噪声的 CPU 版，和片元着色器（Drone.cpp 的 kFrag 里 PENELOPEIA_DISSOLVE 那一段）是同一套式子，改一处要改另一处。
// 给测试对拍（penelopeia_dissolve_test）和算解析的覆盖率。
float dissolveHash(uint32_t x, uint32_t y, uint32_t seed);          // [0, 1)，整数哈希
float dissolveNoise(glm::vec2 pixel, float cellPx, uint32_t seed);   // 两个尺度的值噪声，[0, 1)，均值 0.5；pixel 是片元的中心
// 轮廓的份额：facing 是法线和视线点积的绝对值，正对着相机是 1。入射角 50 度以内是 0、87 度以外是 1，中间平滑。
// topness 是法线和机体竖直轴点积的正部（朝上的面是 1）：朝上的面从追尾相机看本来就是掠射的，不算轮廓，份额乘 (1 − 0.7·topness)
float dissolveEdge(float facing, float topness);
// 留下来的概率。thin 是 1 表示细的部分，topness 同上。正对着相机、不是细的面是 1
float dissolveCoverage(float amount, float facing, float thin, float noise, float topness);
// 颗粒乘在亮度上的系数；正对着相机的面也有（幅度的 0.35），易溶的地方更重
float dissolveGrain(float grain, float amount, float facing, float thin, uint32_t x, uint32_t y, uint32_t seed, float topness);

// 模型自己的桨：枢轴的认法是几何的（Drone.cpp 的 findPropPivot），不认具体的名字
// 某个网格部件从它自己的节点往上找，第一个“名字里带 prop 或 rotor、而且这个部件的包围球以它的原点为毂（球心离原点
// 不到半径的三成）”的节点是枢轴；网格的原点不在桨上的节点自己不算，往上爬到真正的枢轴。
struct PropPivot {
    int32_t row = -1;             // 枢轴在节点表里的序号；找不到是 -1
    glm::dmat4 toPivot{ 1.0 };    // 部件的坐标 → 枢轴的坐标：从枢轴往下到部件的各节局部变换的积（不含枢轴自己的）
};
// sphere 是部件网格的包围球（球心、半径，网格自己的坐标），partRow 是部件的节点在 nodes 里的序号
PropPivot findPropPivot(const std::vector<O5MModelNode>& nodes, int32_t partRow, const glm::dvec4& sphere);
// 位置（机体的坐标，米）落在哪个电机的角上：0 前右、1 后右、2 后左、3 前左（和 flight::torqueFromThrust 同一个布局）
int motorAt(const glm::dvec3& positionInBody);
// 桨每秒转多少弧度（视觉上的，电机满转速时），转角的正负和反扭矩一致：顺时针的电机（0、2）从上往下看往顺时针转
// 顶点着色器的近平面（u）：深度是线性的 (z − 近平面)/z，动态模糊（C20 的后半）从深度反推位置要用同一个数
constexpr double kNearPlane = 0.05;
constexpr double kSpinRadPerSec = 80.0;
// 下一拍的转角：motors 是四个电机的转速（0 到 1），dt 是物理时钟走过的时间
std::array<double, 4> advancePropAngle(const std::array<double, 4>& angle, const std::array<double, 4>& motors, double dt);

// 灯光，基准的坐标里，都是线性的
struct Light {
    glm::vec3 toSun{ 0.0f, 0.0f, 1.0f };    // 指向光源的方向（已归一）
    glm::vec3 sun{ 0.0f };                  // 太阳的辐亮度
    glm::vec3 ambient{ 0.0f };              // 环境光的各向同性项（env0）：漫反射的辐照度已经除过 π，乘反照率就是亮度
    glm::mat3 env1{ 0.0f };                 // 环境光的一阶项（C19）：法线 n 的环境光是 max(ambient + env1·n, 0)，n 在基准的坐标里，列是轴、行是颜色
};

// 默认的灯光（占位，--no-image-light）：太阳从画面的左上、偏相机的背后照过来，在相机的坐标里定，画面怎么转它都跟着。
// 白的、最粗糙的漫反射面正对着太阳时亮度到 0.95 上下，不削顶。
Light defaultLight(const glm::dmat4& cameraC2w);

// 从画面解算的估计（light::Estimate，C19）换给着色器：太阳的辐亮度是颜色乘强度，方向归一；没有太阳时方向取上一回的
Light lightFrom(const light::Estimate& estimate);

// 读进来的模型的样子，给日志和测试看
struct PivotInfo {
    std::string name;                     // 枢轴节点的名字
    int motor = -1;                       // 对到的电机（motorAt）
    glm::vec3 position{ 0.0f };           // 枢轴在机体里的位置，米
    float radius = 0.0f;                  // 桨的半径（包围球的），米
    float discOffset = 0.0f;              // 桨盘在枢轴上方多远（沿着转轴，米）
    float tiltDeg = 0.0f;                 // 转轴离机体竖直轴的角度
};

struct ModelInfo {
    std::string name;                     // 文件名
    size_t parts = 0;                     // 节点，也就是绘制项
    uint32_t triangles = 0;
    size_t materials = 0;                 // 模型自己的材质数（不含桨叶的）
    size_t textures = 0;
    glm::vec3 boundsMin{ 0.0f };          // 包围盒，模型的坐标，米（读进来时的）
    glm::vec3 boundsMax{ 0.0f };
    glm::vec3 sizeMeters{ 0.0f };         // 包围盒各边的长，摆到机体上以后的
    float scale = 1.0f;                   // 摆到机体上时乘的比例
    std::vector<PivotInfo> pivots;        // 模型自己带的桨（ModelOptions::modelProps 开着时认出来的）；空的是没有、或者关着
};

// 粗糙度的下限：再小的话 GGX 的分布在正反射方向上除以 0
constexpr double kMinRoughness = 0.05;

// CPU 版的 Cook-Torrance，给测试对拍。normal 和 view 是世界坐标（和 toSun 同一套），view 指向相机。
// 环境光是 max(ambient + env1·n, 0)，env1 省略时就是常数 ambient。
struct Surface {
    glm::dvec3 albedo{ 1.0 };             // 线性
    glm::dvec3 normal{ 0.0, 0.0, 1.0 };
    glm::dvec3 view{ 0.0, 0.0, 1.0 };
    double metallic = 0.0;
    double roughness = 0.5;
    double ao = 1.0;
    glm::dvec3 emissive{ 0.0 };
};
glm::dvec3 shade(const Surface& surface, const glm::dvec3& toSun, const glm::dvec3& sun,
                 const glm::dvec3& ambient, const glm::dmat3& env1 = glm::dmat3(0.0),
                 const light::SpecCube* envCube = nullptr);

// 材质的现场旋钮（12 月 16 日）：金属度加成（加法，−1 到 1）、粗糙度缩放（乘法，0.05 到 4），和着色器里
// frame.metal 同一条式子（金属夹到 0 到 1、粗糙夹到 kMinRoughness 到 1）。给测试对拍；生产路径上旋钮只在
// GPU 那边生效
Surface knobbed(const Surface& s, double metallicBoost, double roughnessScale);

// sRGB 的码值（0 到 1）换成线性，和它的逆
double srgbToLinear(double code);
double linearToSrgb(double linear);

} // namespace drone

class Drone {
public:
    // dissolve 是溶解噪声的设置（C21）；强度大于 0 时另编一份片元着色器，record 时选
    Drone(O5MDevice& device, const drone::ModelOptions& model, const drone::Propellers& props,
          uint32_t frameSlots, const drone::Dissolve& dissolve = {});

    Drone(const Drone&) = delete;
    Drone& operator=(const Drone&) = delete;

    const drone::ModelInfo& info(void) const { return m_info; }

    // 每一拍：把相机和灯光写进这一帧槽的 UBO。cameraC2w 是背景此刻对应的相机（那一轮的基准里，u），
    // intrinsics 按 832x464 给；drawWidth、drawHeight 是绘制区域的大小（目标图的像素）。
    // 要在录这一帧的命令以前调用，也就是这一槽的 fence 等过以后。neuralFrame 是这一拍上屏的神经帧的序号，
    // 溶解噪声拿它当种子（换一张神经帧换一次图案）
    void setFrame(size_t frameSlot, const glm::dmat4& cameraC2w, const cam::Intrinsics& intrinsics,
                  uint32_t drawWidth, uint32_t drawHeight, const drone::Light& light, uint32_t neuralFrame = 0);

    // 材质的现场旋钮（12 月 16 日）：金属度加成（加到每个材质采样的金属度上，−1 到 1）和粗糙度缩放
    // （乘在采样的粗糙度上，0.05 到 4）。中性值 0 和 1 逐字节不变；下一拍生效
    void setMetalKnobs(float metallicBoost, float roughnessScale) {
        m_metallicBoost = metallicBoost;
        m_roughnessScale = roughnessScale;
    }

    // 镜面环境光（C22）：CPU 上画好的立方图（light::Worker::cube()），拷进上传缓冲、标脏；下一次
    // recordEnvUpload 拷进 GPU。传过这份就开着（着色器 frame.metal.z 的旗子）；没传（--no-specular-env、
    // 或者没有画面解算）就是原来的路，逐字节不变
    void setSpecularEnv(const light::SpecCube& cube);

    // 立方图脏了就拷进 GPU（六级 mip 是 CPU 上盒滤波好的，按级拷）。渲染通道外面调用：场景通道的回调里、
    // rendering 开始以前（Composer 的 Scene::envUpload）
    void recordEnvUpload(vk::raii::CommandBuffer& cmd);

    // 在场景通道的 rendering 里、背景之后调用；视口和裁剪要已经设成绘制矩形（Composer::draw 的 Scene）。
    // bodyToWorld：机体系（x 前、y 左、z 上，米）到那一轮基准的变换，平移是 u；metresPerU 把米换成 u。
    // motors 是四个电机的转速（0 到 1）。flightT 是飞行的物理时钟（秒），桨叶的转角按它积分；
    // 时钟倒退（重新起飞）时转角归零。dissolve：用带溶解噪声的那一套管线（构造时给了强度大于 0 的 Dissolve 才有）
    void record(vk::raii::CommandBuffer& cmd, size_t frameSlot, const glm::dmat4& bodyToWorld,
                double metresPerU, const std::array<double, 4>& motors, double flightT, bool dissolve = false);

private:
    struct Material {
        O5MMaterialResource::MaterialParamsGLSL params;
        std::array<vk::ImageView, 5> views{};   // 基色、金属度粗糙度、法线、遮蔽、自发光；空的是没有这张贴图
        DescriptorSet set;                 // set 2：五张贴图，缺的绑默认的
        bool doubleSided = false;
        bool blend = false;                // alphaMode 是 BLEND：半透明，不写深度，排在最后画
    };

    struct DrawItem {
        vk::Buffer vertices = nullptr;
        vk::Buffer indices = nullptr;
        uint32_t firstIndex = 0;
        uint32_t indexCount = 0;
        glm::mat4 model{ 1.0f };           // 模型的坐标（米）→ 机体
        uint32_t material = 0;
        float opacity = 1.0f;              // 不透明度乘在材质的 alpha 上（桨盘）
        float thin = 0.0f;                 // 溶解噪声（C21）：1 是细的部分（桨叶、桨盘、模型自己的桨），整体溶
        // 模型自己的桨（pivot 不小于 0）：转着画时矩阵是“枢轴节点的变换 · 绕 axis 的旋转 · pivotLocal”，
        // 也就是枢轴节点转了、它下面的网格跟着走；不转时就是 model
        int32_t pivot = -1;
        glm::mat4 pivotBase{ 1.0f };       // 枢轴节点的坐标 → 机体
        glm::mat4 pivotLocal{ 1.0f };      // 部件的坐标 → 枢轴的坐标（不含缩放和摆到机体上的变换）
    };

    // 管线的四种：单面/双面 × 不透明/半透明
    enum class Variant : uint32_t { kSingle, kDouble, kBlendSingle, kBlendDouble, kCount };
    static uint32_t variantOf(const Material& material);

    uint32_t addModelMaterial(const O5MResourceHandle<O5MMaterialResource>& source);
    uint32_t addFlatMaterial(const glm::vec4& albedo, float metallic, float roughness, const glm::vec4& emissive,
                             bool doubleSided, bool blend);
    // 桨的几何和两个平的材质：桨盘总有（单位半径的一片），blades 时加自己生成的两片桨叶
    void buildPropGeometry(bool blades);
    void finalizeMaterials(void);

    O5MDevice& m_device;
    O5MShaderResource m_vs;
    O5MShaderResource m_fs;
    O5MShaderResource m_fsDissolve;      // 带溶解噪声的那一份（强度大于 0 时才编）
    O5MDescriptorAllocator m_descriptors;
    DescriptorSetLayoutHandle m_frameLayout = 0;
    DescriptorSetLayoutHandle m_materialsLayout = 0;
    DescriptorSetLayoutHandle m_texturesLayout = 0;
    vk::raii::Sampler m_sampler = nullptr;

    // 模型和它的资源。先于下面用它们的描述符集析构
    O5MModelAsset m_asset;
    std::vector<DrawItem> m_model;         // 不透明的排在前面，半透明的在后面
    std::vector<Material> m_materials;
    drone::ModelInfo m_info;

    // 每帧槽一份的相机和灯光
    std::vector<std::pair<vk::raii::Buffer, vk::raii::DeviceMemory>> m_frameBuffers;
    std::vector<DescriptorSet> m_frameSets;
    // 材质的表，写一次
    std::pair<vk::raii::Buffer, vk::raii::DeviceMemory> m_materialsBuffer = { nullptr, nullptr };
    DescriptorSet m_materialsSet;
    // 缺贴图时用的 1x1：白（sRGB）、白（线性）、平的法线（线性）
    std::array<std::pair<vk::raii::Image, vk::raii::DeviceMemory>, 3> m_defaultImages{
        { { nullptr, nullptr }, { nullptr, nullptr }, { nullptr, nullptr } },
    };
    std::array<vk::raii::ImageView, 3> m_defaultViews{ nullptr, nullptr, nullptr };

    std::array<std::unique_ptr<O5MPipeline>, static_cast<size_t>(Variant::kCount)> m_pipelines;
    // 带溶解噪声的那一套（C21），和上面的一一对应；强度是 0 时都是空的
    std::array<std::unique_ptr<O5MPipeline>, static_cast<size_t>(Variant::kCount)> m_dissolvePipelines;
    drone::Dissolve m_dissolve;
    float m_metallicBoost = 0.0f;        // 材质的现场旋钮（12 月 16 日）：金属度加成、粗糙度缩放
    float m_roughnessScale = 1.0f;

    // 镜面环境光（C22）：CPU 画好的立方图上传成 RGBA16F 的 samplerCube（六级 mip，CPU 上盒滤波好，按级拷）。
    // 上传缓冲 4 份轮着用：帧在飞（kFramesInFlight）的时候 CPU 可能已经在写下一份内容
    static constexpr uint32_t kEnvSize = light::SpecCube::kSize;
    static constexpr uint32_t kEnvLevels = light::SpecCube::kLevels;
    static constexpr uint32_t kEnvStagingCount = 4;
    std::pair<vk::raii::Image, vk::raii::DeviceMemory> m_envImage = { nullptr, nullptr };
    vk::raii::ImageView m_envView = nullptr;
    vk::raii::Sampler m_envSampler = nullptr;
    std::array<std::pair<vk::raii::Buffer, vk::raii::DeviceMemory>, kEnvStagingCount> m_envStaging{
        { { nullptr, nullptr }, { nullptr, nullptr }, { nullptr, nullptr }, { nullptr, nullptr } },
    };
    std::array<uint8_t*, kEnvStagingCount> m_envMapped{};
    uint32_t m_envNextStaging = 0;       // 下一次 setSpecularEnv 写哪一份
    uint32_t m_envDirtyStaging = 0;      // recordEnvUpload 拷哪一份（setSpecularEnv 定）
    bool m_envDirty = false;
    bool m_envOn = false;                // 传过至少一次：着色器的旗子（frame.metal.z）

    // 桨叶和桨盘：几何在桨自己的坐标里（z 是转轴），record 时乘上电机的位置和转角。桨盘是单位半径的一片，record 时缩放
    bool m_props = false;              // 自己生成的桨叶和桨盘都在（C18 的做法）
    bool m_discs = false;              // 桨盘在（自己生成的，或者盖在模型的枢轴上的）
    std::pair<vk::raii::Buffer, vk::raii::DeviceMemory> m_propVertices = { nullptr, nullptr };
    std::pair<vk::raii::Buffer, vk::raii::DeviceMemory> m_propIndices = { nullptr, nullptr };
    uint32_t m_bladeIndexCount = 0;
    uint32_t m_bladeFirst = 0;
    uint32_t m_discIndexCount = 0;
    uint32_t m_discFirst = 0;
    uint32_t m_bladeMaterial = 0;
    uint32_t m_discMaterial = 0;
    std::array<glm::dvec3, 4> m_motorPositions{};   // 机体系，米
    double m_propRadius = 0.0;                      // 自己生成的桨的半径，米
    std::array<double, 4> m_propAngle{};            // 弧度，四个电机的桨各一个
    double m_lastFlightT = 0.0;
    bool m_flightStarted = false;

    // 模型自己的桨：枢轴
    struct Pivot {
        glm::dvec3 axis{ 0.0, 0.0, 1.0 };    // 转轴，枢轴自己的坐标，已归一、在机体里朝上（+z）
        glm::dvec3 position{ 0.0 };           // 枢轴的原点在机体里的位置，米
        glm::dmat3 frame{ 1.0 };              // 桨盘的坐标 → 机体：第三列是转轴在机体里的方向
        double discOffset = 0.0;              // 桨盘离枢轴的原点多远（沿着转轴，米）：桨沿转轴最高的地方，桨未必在枢轴的原点上
        double radius = 0.0;                  // 桨的半径，米
        int motor = -1;
    };
    std::vector<Pivot> m_pivots;
    bool m_modelProps = false;                // 模型自己的桨在转（认出了枢轴，桨也开着）
};
