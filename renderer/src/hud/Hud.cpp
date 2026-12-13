#include "hud/Hud.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>

#include "imgui.h"
#include "imgui_impl_vulkan.h"

namespace {

void checkVkResult(VkResult err) {
    if (err != VK_SUCCESS) {
        fprintf(stderr, "ImGui Vulkan 调用返回 %d\n", static_cast<int>(err));
    }
}

float srgbChannelToLinear(float s) {
    return s <= 0.04045f ? (s / 12.92f) : std::pow((s + 0.055f) / 1.055f, 2.4f);
}

std::array<uint8_t, 256> makeSrgbLut(void) {
    std::array<uint8_t, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        const float lin = srgbChannelToLinear(static_cast<float>(i) / 255.0f);
        lut[static_cast<size_t>(i)] = static_cast<uint8_t>(std::clamp(std::lround(lin * 255.0f), 0l, 255l));
    }
    return lut;
}

bool fileExists(const char* path) {
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec);
}

// 绘制居中的双向条（-1..+1）：负值往左，正值往右，直观展示 ACK 的六根相机轴。
void drawAxisBar(const char* label, float value, float width) {
    const float clamped = std::clamp(value, -1.0f, 1.0f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const float height = 13.0f;
    const ImVec2 end(pos.x + width, pos.y + height);

    dl->AddRectFilled(pos, end, IM_COL32(28, 34, 42, 220), 2.0f);
    const float midX = pos.x + width * 0.5f;
    dl->AddLine(ImVec2(midX, pos.y + 1.0f), ImVec2(midX, end.y - 1.0f), IM_COL32(95, 105, 120, 180));

    if (std::fabs(clamped) > 0.005f) {
        const float x0 = clamped > 0.0f ? midX : midX + clamped * (width * 0.5f);
        const float x1 = clamped > 0.0f ? midX + clamped * (width * 0.5f) : midX;
        const ImU32 fill = clamped > 0.0f ? IM_COL32(72, 196, 255, 220) : IM_COL32(255, 168, 72, 220);
        dl->AddRectFilled(ImVec2(x0, pos.y + 1.5f), ImVec2(x1, end.y - 1.5f), fill, 1.5f);
    }
    dl->AddRect(pos, end, IM_COL32(75, 85, 100, 160), 2.0f);

    char buf[32];
    std::snprintf(buf, sizeof(buf), "%s %+.2f", label, value);
    const ImVec2 ts = ImGui::CalcTextSize(buf);
    dl->AddText(ImVec2(pos.x + 4.0f, pos.y + (height - ts.y) * 0.5f), IM_COL32(235, 240, 248, 240), buf);
    ImGui::Dummy(ImVec2(width, height));
}

// 底部输入叠层的单个键帽。
void drawKeyCap(ImDrawList* dl, ImVec2 pos, ImVec2 size, const char* label, bool down) {
    const ImVec2 end(pos.x + size.x, pos.y + size.y);
    const ImU32 bg = down ? IM_COL32(68, 200, 255, 230) : IM_COL32(18, 22, 28, 175);
    const ImU32 border = down ? IM_COL32(190, 242, 255, 255) : IM_COL32(125, 138, 155, 180);
    const ImU32 fg = down ? IM_COL32(10, 16, 24, 255) : IM_COL32(225, 232, 240, 230);
    dl->AddRectFilled(pos, end, bg, 3.0f);
    dl->AddRect(pos, end, border, 3.0f, 0, down ? 1.5f : 1.0f);
    const ImVec2 textSize = ImGui::CalcTextSize(label);
    const ImVec2 textPos(pos.x + (size.x - textSize.x) * 0.5f, pos.y + (size.y - textSize.y) * 0.5f);
    dl->AddText(textPos, fg, label);
}

void drawSectionLabel(const char* text) {
    ImGui::Separator();
    ImGui::TextColored(ImVec4(0.54f, 0.80f, 1.0f, 1.0f), "%s", text);
}

// 折到 [−180, 180)：目标在视线左边还是右边
double bearing180(double deg) {
    double d = std::fmod(deg + 180.0, 360.0);
    if (d < 0.0) {
        d += 360.0;
    }
    return d - 180.0;
}

// 分:秒
void clockText(double seconds, char (&out)[8]) {
    if (!(seconds > 0.0)) {
        seconds = 0.0;
    }
    const int total = static_cast<int>(seconds + 0.5);
    std::snprintf(out, sizeof(out), "%02d:%02d", total / 60, total % 60);
}

// 轨迹的颜色：信号弱是蓝，强是琥珀
ImU32 signalColor(float signal) {
    const float t = std::clamp(signal, 0.0f, 1.0f);
    const auto lerp = [t](int a, int b) { return static_cast<int>(a + (b - a) * t); };
    return IM_COL32(lerp(90, 255), lerp(150, 205), lerp(255, 90), 235);
}

} // namespace

Hud::Hud(const Init& init) : m_srgbToLinear(makeSrgbLut()) {
    IMGUI_CHECKVERSION();
    m_context = ImGui::CreateContext();
    ImGui::SetCurrentContext(m_context);

    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;   // 不在工作目录写 imgui.ini
    io.LogFilename = nullptr;

    // 字体：一个等宽的拉丁字体，配一个带中文字形的字体合并进来；Retina 上由 v1.93 的动态字图按缩放光栅化。
    // 候选路径按平台给，Init 里指定的排在最前。等宽的都找不到时回退到内置字体；
    // 中文的都找不到时 m_hasCjkFont 是 false，HUD 改用英文的标签。
    std::initializer_list<const char*> monoCandidates;
    std::initializer_list<const char*> cjkCandidates;
#if defined(__APPLE__)
    monoCandidates = {"/System/Library/Fonts/SFNSMono.ttf"};
    cjkCandidates = {
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    };
#elif defined(__linux__)
    // Debian 和 Ubuntu 上常见的几个包：fonts-dejavu-core、fonts-liberation、fonts-noto-cjk、
    // fonts-wqy-microhei、fonts-droid-fallback。ImGui 只认 TrueType 的轮廓，所以不列 Noto 的 .otf。
    // NotoSansCJK-Regular.ttc 取的是第一个字面，汉字都有，个别字的写法偏日式；要简体的字形就用
    // --font-cjk 指定别的字体。
    monoCandidates = {
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    };
    cjkCandidates = {
        "/usr/share/fonts/opentype-noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    };
#endif
    // 先试 Init 里指定的那一个，再按顺序试候选路径。返回加载成功的字体的指针，都不行就是空。
    const auto loadFirst = [&io](const std::string& overridePath, std::initializer_list<const char*> candidates,
                                 float px, const ImFontConfig* cfg) -> ImFont* {
        const auto tryLoad = [&](const char* path) -> ImFont* {
            // 文件不存在就不去加载：ImGui 对打不开的字体文件是断言。
            return fileExists(path) ? io.Fonts->AddFontFromFileTTF(path, px, cfg) : nullptr;
        };
        if (!overridePath.empty()) {
            if (ImFont* font = tryLoad(overridePath.c_str())) {
                return font;
            }
            std::fprintf(stderr, "HUD：加载不了字体 %s，改用系统字体\n", overridePath.c_str());
        }
        for (const char* path : candidates) {
            if (ImFont* font = tryLoad(path)) {
                return font;
            }
        }
        return nullptr;
    };
    constexpr float kFontPx = 11.5f;
    if (loadFirst(init.monoFontPath, monoCandidates, kFontPx, nullptr) == nullptr) {
        io.Fonts->AddFontDefault();
    }
    {
        ImFontConfig cfg;
        cfg.MergeMode = true;
        cfg.PixelSnapH = true;
        m_hasCjkFont = loadFirst(init.cjkFontPath, cjkCandidates, kFontPx + 0.5f, &cfg) != nullptr;
    }

    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowPadding = ImVec2(7.0f, 5.0f);
    style.FramePadding = ImVec2(4.0f, 1.5f);
    style.ItemSpacing = ImVec2(5.0f, 2.0f);
    style.WindowRounding = 4.0f;
    style.FrameRounding = 2.0f;
    style.WindowBorderSize = 1.0f;
    style.Colors[ImGuiCol_WindowBg] = ImVec4(0.06f, 0.08f, 0.11f, 0.78f);
    style.Colors[ImGuiCol_Border] = ImVec4(0.32f, 0.40f, 0.52f, 0.55f);
    style.Colors[ImGuiCol_FrameBg] = ImVec4(0.11f, 0.14f, 0.19f, 0.85f);
    style.Colors[ImGuiCol_PlotLines] = ImVec4(0.36f, 0.82f, 1.00f, 1.00f);
    style.Colors[ImGuiCol_Separator] = ImVec4(0.35f, 0.44f, 0.56f, 0.45f);

    VkFormat colorFormat = static_cast<VkFormat>(init.colorFormat);
    ImGui_ImplVulkan_InitInfo vkInfo{};
    vkInfo.ApiVersion = VK_API_VERSION_1_3;
    vkInfo.Instance = init.instance;
    vkInfo.PhysicalDevice = init.physicalDevice;
    vkInfo.Device = init.device;
    vkInfo.QueueFamily = init.queueFamily;
    vkInfo.Queue = init.queue;
    vkInfo.DescriptorPoolSize = 32;
    vkInfo.MinImageCount = std::max(2u, init.minImageCount);
    vkInfo.ImageCount = std::max(vkInfo.MinImageCount, init.imageCount);
    vkInfo.UseDynamicRendering = true;
    vkInfo.PipelineInfoMain.PipelineRenderingCreateInfo.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
    vkInfo.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    vkInfo.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &colorFormat;
    // 动态渲染下，同一个 rendering 里的管线都要按它的附件格式建：合成通道带深度附件时（前景，C1）
    // 这里也要带，init.depthFormat 由调用方按合成通道的配置给
    vkInfo.PipelineInfoMain.PipelineRenderingCreateInfo.depthAttachmentFormat =
        static_cast<VkFormat>(init.depthFormat);
    vkInfo.CheckVkResultFn = checkVkResult;

    if (!ImGui_ImplVulkan_Init(&vkInfo)) {
        ImGui::DestroyContext(m_context);
        m_context = nullptr;
        throw std::runtime_error("Dear ImGui Vulkan 后端初始化失败");
    }
}

Hud::~Hud() {
    if (m_context != nullptr) {
        ImGui::SetCurrentContext(m_context);
        ImGui_ImplVulkan_Shutdown();
        ImGui::DestroyContext(m_context);
        m_context = nullptr;
    }
}

void Hud::setMinImageCount(uint32_t count) {
    if (m_context != nullptr) {
        ImGui::SetCurrentContext(m_context);
        ImGui_ImplVulkan_SetMinImageCount(std::max(2u, count));
    }
}

void Hud::build(vk::Extent2D framebufferExtent, float contentScale, float deltaSeconds,
                const HudData& data, bool showPanels, bool showInputOverlay) {
    m_hasDrawData = false;
    if (m_context == nullptr || framebufferExtent.width == 0 || framebufferExtent.height == 0) {
        return;
    }
    // 仪器面板（--game）跟着游戏走，不受调试面板的开关影响：玩的时候按 H 只收起调试的那一块
    const bool showGame = data.game != nullptr;
    if (!showPanels && !showInputOverlay && !showGame) {
        return;
    }

    ImGui::SetCurrentContext(m_context);
    ImGuiIO& io = ImGui::GetIO();
    const float scale = std::clamp(contentScale, 1.0f, 4.0f);
    const float displayW = static_cast<float>(framebufferExtent.width) / scale;
    const float displayH = static_cast<float>(framebufferExtent.height) / scale;
    io.DisplaySize = ImVec2(displayW, displayH);
    io.DisplayFramebufferScale = ImVec2(scale, scale);
    io.DeltaTime = deltaSeconds > 1e-4f ? std::min(deltaSeconds, 0.25f) : (1.0f / 60.0f);

    ImGui_ImplVulkan_NewFrame();
    ImGui::NewFrame();

    if (showPanels) {
        drawMainPanel(data, std::max(120.0f, displayH - 16.0f));
    }
    if (showGame) {
        drawGameOverlay(data, displayW, displayH);
        drawGamePanel(data, displayW);
    }
    if (showInputOverlay) {
        drawInputOverlay(data, displayW, displayH);
    }

    ImGui::Render();
    linearizeColors();
    m_hasDrawData = true;
}

void Hud::record(vk::raii::CommandBuffer& command) {
    if (!m_hasDrawData || m_context == nullptr) {
        return;
    }
    ImGui::SetCurrentContext(m_context);
    ImDrawData* drawData = ImGui::GetDrawData();
    if (drawData != nullptr && drawData->CmdListsCount > 0) {
        ImGui_ImplVulkan_RenderDrawData(drawData, *command);
    }
}

void Hud::drawMainPanel(const HudData& data, float maxHeight) {
    constexpr float kPanelWidth = 312.0f;
    ImGui::SetNextWindowPos(ImVec2(8.0f, 8.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSizeConstraints(ImVec2(kPanelWidth, 0.0f), ImVec2(kPanelWidth, maxHeight));
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs |
                                   ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                                   ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav;
    if (!ImGui::Begin("##PenelopeiaHUD", nullptr, flags)) {
        ImGui::End();
        return;
    }

    // 1. 标题
    const char* scene = data.scene.empty() ? "-" : data.scene.c_str();
    ImGui::Text("Penelopeia  %s / %s", data.source.c_str(), scene);
    if (data.paused) {
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.25f, 1.0f), "[%s]", m_hasCjkFont ? "暂停" : "PAUSED");
    }
    if (data.pacerState == Pacer::State::Starved) {
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.28f, 1.0f), "[%s]", m_hasCjkFont ? "欠载" : "UNDERRUN");
    }
    ImGui::Text("%ux%u %s %.0ffps | %s%s", data.width, data.height, data.codec.c_str(), data.streamFps,
                data.deviceName.c_str(),
                data.validationEnabled ? (m_hasCjkFont ? " [验证]" : " [VAL]") : "");

    // 2. 渲染
    drawSectionLabel(m_hasCjkFont ? "渲染" : "Render");
    ImGui::Text("%4.1f fps | p50 %.1f  p95 %.1f  p99 %.1f ms",
                data.renderFps, data.frameMsP50, data.frameMsP95, data.frameMsP99);
    if (data.frameMsHistory != nullptr && data.frameMsHistoryCount > 1) {
        ImGui::PlotLines("##frameMs", data.frameMsHistory, data.frameMsHistoryCount, 0, nullptr,
                         0.0f, 35.0f, ImVec2(-1.0f, 18.0f));
    }
    // GPU 花在这一拍命令上的时间，不含等垂直同步，所以比上面那个帧间隔小得多。
    // 上传只在这一拍换了神经帧时有，重投影只在转了的拍上有，所以它们的中位数只在那些拍上算。
    // 三个数放在一行放不下 312 点的面板，分两行。
    if (!data.gpuSupported) {
        ImGui::Text("%s", m_hasCjkFont ? "GPU --  这个运行时不支持时间戳查询"
                                       : "GPU --  no timestamp queries on this runtime");
    } else if (!data.hasGpu) {
        ImGui::Text("GPU --");
    } else {
        ImGui::Text("GPU %.3f ms (p95 %.3f)", data.gpuFrameMsP50, data.gpuFrameMsP95);
        if (data.hasGpuWarp) {
            ImGui::Text(m_hasCjkFont ? "传 %.3f  扭 %.3f  合 %.3f" : "up %.3f  wrp %.3f  cmp %.3f",
                        data.gpuUploadMsP50, data.gpuWarpMsP50, data.gpuCompositeMsP50);
        } else {
            ImGui::Text(m_hasCjkFont ? "传 %.3f  合 %.3f" : "up %.3f  cmp %.3f",
                        data.gpuUploadMsP50, data.gpuCompositeMsP50);
        }
    }

    // 3. 播放
    drawSectionLabel(m_hasCjkFont ? "播放" : "Playback");
    if (data.hasFrame) {
        ImGui::Text("%4.1f fps | #%llu (c%u f%u) | %s %zu/%u",
                    data.neuralFps, static_cast<unsigned long long>(data.currentFrameId),
                    data.currentChunk, unsigned(data.currentIdx),
                    m_hasCjkFont ? "缓冲" : "buf", data.bufferDepth, data.bufferTarget);
    } else {
        ImGui::Text("--.- fps | %s | %s %zu/%u",
                    m_hasCjkFont ? "等待首帧" : "waiting",
                    m_hasCjkFont ? "缓冲" : "buf", data.bufferDepth, data.bufferTarget);
    }
    if (data.depthHistory != nullptr && data.depthHistoryCount > 1) {
        const float maxDepth = std::max(16.0f, static_cast<float>(data.bufferTarget) * 2.0f);
        ImGui::PlotLines("##depth", data.depthHistory, data.depthHistoryCount, 0, nullptr,
                         0.0f, maxDepth, ImVec2(-1.0f, 18.0f));
    }
    if (data.pacerState == Pacer::State::Starved) {
        ImGui::TextColored(ImVec4(1.0f, 0.42f, 0.32f, 1.0f),
                           m_hasCjkFont ? "欠载 %llu  重复 %llu  客丢 %llu  云丢 %u"
                                        : "underrun %llu  rep %llu  drop %llu/%u",
                           static_cast<unsigned long long>(data.underruns),
                           static_cast<unsigned long long>(data.repeats),
                           static_cast<unsigned long long>(data.clientDropped),
                           data.serverDroppedChunks);
    } else {
        ImGui::Text(m_hasCjkFont ? "欠载 %llu  重复 %llu  客丢 %llu  云丢 %u"
                                 : "underrun %llu  rep %llu  drop %llu/%u",
                    static_cast<unsigned long long>(data.underruns),
                    static_cast<unsigned long long>(data.repeats),
                    static_cast<unsigned long long>(data.clientDropped),
                    data.serverDroppedChunks);
    }

    // 4. 延迟分段
    drawSectionLabel(m_hasCjkFont ? "延迟分段 (p50 ms)" : "Latency (p50 ms)");
    if (data.hasLatency) {
        const double total = data.genMsP50 + data.encodeMsP50 + data.netMsP50 +
                             data.bufferMsP50 + data.displayMsP50;
        ImGui::Text(m_hasCjkFont ? "生 %.0f 编 %.1f 网 %.1f 缓 %.0f 显 %.1f = %.0f"
                                 : "gen %.0f enc %.1f net %.1f buf %.0f dsp %.1f = %.0f",
                    data.genMsP50, data.encodeMsP50, data.netMsP50,
                    data.bufferMsP50, data.displayMsP50, total);
    } else {
        ImGui::Text("%s", m_hasCjkFont ? "等待首帧和时钟样本..." : "waiting for samples...");
    }
    if (data.hasOffset) {
        if (std::fabs(data.clockOffsetMs) >= 10000.0) {
            ImGui::Text(m_hasCjkFont ? "RTT %.2f/%.2f ms (p50/min) | 偏移 %.1fs"
                                     : "RTT %.2f/%.2f ms | off %.1fs",
                        data.rttMsP50, data.rttMsMin, data.clockOffsetMs / 1000.0);
        } else {
            ImGui::Text(m_hasCjkFont ? "RTT %.2f/%.2f ms (p50/min) | 偏移 %+.1fms"
                                     : "RTT %.2f/%.2f ms | off %+.1fms",
                        data.rttMsP50, data.rttMsMin, data.clockOffsetMs);
        }
    } else {
        ImGui::Text("RTT -- | %s --", m_hasCjkFont ? "偏移" : "off");
    }

    // 5. 引擎（STATS）
    drawSectionLabel(m_hasCjkFont ? "引擎 (STATS)" : "Engine (STATS)");
    if (data.latestStats.has_value()) {
        const wire::Stats& s = *data.latestStats;
        const double ditMs = static_cast<double>(s.tDitEnd - s.tGenStart) / 1e6;
        const double decMs = static_cast<double>(s.tDecodeEnd - s.tDitEnd) / 1e6;
        char spcBuf[24];
        if (std::isfinite(s.sPerChunk)) {
            std::snprintf(spcBuf, sizeof(spcBuf), "%.2f s/c", s.sPerChunk);
        } else {
            std::snprintf(spcBuf, sizeof(spcBuf), "-- s/c");
        }
        ImGui::Text("c%u %s | DiT %.0f Dec %.0f ms", s.chunk, spcBuf, ditMs, decMs);
        if (s.vramTotalMb > 0) {
            ImGui::Text(m_hasCjkFont ? "队列 %u | 显存 %.1f/%.1f GB" : "queue %u | VRAM %.1f/%.1f GB",
                        s.queueChunks, static_cast<double>(s.vramUsedMb) / 1024.0,
                        static_cast<double>(s.vramTotalMb) / 1024.0);
        } else {
            ImGui::Text(m_hasCjkFont ? "队列 %u | 显存 --" : "queue %u | VRAM --", s.queueChunks);
        }
        if (data.chunkSecHistory != nullptr && data.chunkSecHistoryCount > 1) {
            ImGui::PlotLines("##chunkSec", data.chunkSecHistory, data.chunkSecHistoryCount, 0, nullptr,
                             0.0f, 2.0f, ImVec2(-1.0f, 18.0f));
        }
    } else {
        ImGui::Text("%s", m_hasCjkFont ? "等待 STATS..." : "waiting for STATS...");
    }

    // 6. 输入（ACK）
    drawSectionLabel(m_hasCjkFont ? "输入 (ACK)" : "Input (ACK)");
    if (data.latestAck.has_value()) {
        const wire::Ack& a = *data.latestAck;
        char seqBuf[24], slotBuf[16];
        if (a.onsetSeq != wire::kNoneU32) {
            std::snprintf(seqBuf, sizeof(seqBuf), "%u", a.onsetSeq);
        } else {
            std::snprintf(seqBuf, sizeof(seqBuf), "-");
        }
        if (a.onsetSlot.has_value()) {
            std::snprintf(slotBuf, sizeof(slotBuf), "%u", unsigned(*a.onsetSlot));
        } else {
            std::snprintf(slotBuf, sizeof(slotBuf), "-");
        }
        ImGui::Text("c%u  seq %s  slot %s", a.chunk, seqBuf, slotBuf);
        const float barW = (ImGui::GetContentRegionAvail().x - 10.0f) / 3.0f;
        drawAxisBar("Fwd", a.axes[0], barW); ImGui::SameLine();
        drawAxisBar("Str", a.axes[1], barW); ImGui::SameLine();
        drawAxisBar("Ver", a.axes[2], barW);
        drawAxisBar("Pit", a.axes[3], barW); ImGui::SameLine();
        drawAxisBar("Yaw", a.axes[4], barW); ImGui::SameLine();
        drawAxisBar("Rol", a.axes[5], barW);
    } else {
        ImGui::Text("%s", m_hasCjkFont ? "等待 ACK..." : "waiting for ACK...");
    }

    // 7. 相机：玩家此刻的朝向，和上屏的这一帧生成时的朝向。两者之差是重投影要盖住的角度。
    //    面板宽 312 点，放不下一行，分两行。
    drawSectionLabel(m_hasCjkFont ? "相机" : "Camera");
    {
        const char* deg = m_hasCjkFont ? "\xc2\xb0" : "";     // 度的符号；默认字体里没有
        char line[160];
        std::snprintf(line, sizeof(line), m_hasCjkFont ? "玩家 Y%+7.1f%s P%+6.1f%s" : "player Y%+7.1f%s P%+6.1f%s",
                      data.camYawDeg, deg, data.camPitchDeg, deg);
        ImGui::Text("%s", line);
        if (data.hasFramePose) {
            std::snprintf(line, sizeof(line),
                          m_hasCjkFont ? "帧   Y%+7.1f%s P%+6.1f%s | 差 %5.1f%s"
                                       : "frame  Y%+7.1f%s P%+6.1f%s | gap %5.1f%s",
                          data.frameYawDeg, deg, data.framePitchDeg, deg, data.poseDeltaDeg, deg);
        } else {
            std::snprintf(line, sizeof(line),
                          m_hasCjkFont ? "帧的位姿要开 --poses" : "frame poses need --poses");
        }
        ImGui::Text("%s", line);
        // 重投影：这一拍有没有按玩家相机把画面转过去，转了多少，是不是只转到了上限
        if (data.hasFramePose) {
            if (!data.warpEnabled) {
                std::snprintf(line, sizeof(line), "%s",
                              m_hasCjkFont ? "重投影 关（--no-warp）" : "warp off (--no-warp)");
            } else if (data.warped) {
                std::snprintf(line, sizeof(line), m_hasCjkFont ? "重投影 转了 %.1f%s%s  上限 %.0f%s [ ]" : "warp %.1f%s%s  max %.0f%s [ ]",
                              data.warpAppliedDeg, deg,
                              data.warpClamped ? (m_hasCjkFont ? "  到上限" : "  capped") : "", data.warpMaxDeg, deg);
            } else {
                std::snprintf(line, sizeof(line), m_hasCjkFont ? "重投影 不转  上限 %.0f%s [ ]" : "warp idle  max %.0f%s [ ]",
                              data.warpMaxDeg, deg);
            }
            ImGui::Text("%s", line);
        }
    }

    // 8. 帮助
    ImGui::Separator();
    ImGui::TextColored(ImVec4(0.75f, 0.80f, 0.86f, 0.90f), "%s",
                       data.game == nullptr
                           ? (m_hasCjkFont ? "H HUD  Space 暂停  R 重开  右键 望远镜  [ ] 钳制  Esc 退出"
                                           : "H HUD  Space Pause  R Reset  RMB Scope  [ ] Warp  Esc Quit")
                           : (m_hasCjkFont ? "H HUD  Space 暂停  R 重开  F 定位  右键 望远镜  [ ] 钳制  Esc 退出"
                                           : "H HUD  Space Pause  R Reset  F Fix  RMB Scope  [ ] Warp  Esc Quit"));

    ImGui::End();
}

// 游戏（--game）的仪器面板，右上角：状态和计时、朝向条（带指回落点的针）、信号计、轨迹图。
// 全部是精确的那一层（客户端自己的几何），只读 HudData 里的游戏状态，不碰画面
void Hud::drawGamePanel(const HudData& data, float displayWidth) {
    const game::Observation& o = *data.game;
    const bool cjk = m_hasCjkFont;
    constexpr float kWidth = 224.0f;
    constexpr float kPi = 3.14159265f;
    constexpr ImU32 kPanel = IM_COL32(18, 22, 28, 225);
    constexpr ImU32 kBorder = IM_COL32(75, 85, 100, 200);
    constexpr ImU32 kDim = IM_COL32(150, 160, 175, 235);
    constexpr ImU32 kText = IM_COL32(235, 240, 248, 240);
    constexpr ImU32 kWhite = IM_COL32(255, 255, 255, 255);
    constexpr ImU32 kAmber = IM_COL32(255, 184, 64, 255);
    constexpr ImU32 kGreen = IM_COL32(77, 242, 115, 255);
    constexpr ImU32 kRed = IM_COL32(255, 96, 80, 255);

    ImGui::SetNextWindowPos(ImVec2(displayWidth - 8.0f, 8.0f), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(kWidth, 0.0f));
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                   ImGuiWindowFlags_NoNav;
    if (!ImGui::Begin("##PenelopeiaGame", nullptr, flags)) {
        ImGui::End();
        return;
    }
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float inner = std::max(ImGui::GetContentRegionAvail().x, 100.0f);
    const float line = ImGui::GetTextLineHeight();

    // 1. 状态和计时：进行中右边是剩下的时间，结束了是用过的
    int fixed = 0;
    for (const game::BeaconView& b : o.beacons) {
        fixed += b.fixed ? 1 : 0;
    }
    char clock[8];
    const char* state = "";
    ImU32 stateColor = kText;
    switch (o.phase) {
        case game::Phase::Armed:
            state = cjk ? "等画面…" : "waiting";
            stateColor = kDim;
            std::snprintf(clock, sizeof(clock), "--:--");
            break;
        case game::Phase::Playing:
            clockText(o.remaining, clock);
            break;
        case game::Phase::Won:
            state = cjk ? "提交成功" : "SUBMITTED";
            stateColor = kGreen;
            clockText(o.elapsed, clock);
            break;
        case game::Phase::Lost:
            state = cjk ? "时间到了" : "TIME UP";
            stateColor = kRed;
            clockText(o.elapsed, clock);
            break;
    }
    const ImVec2 row = ImGui::GetCursorScreenPos();
    dl->AddText(row, stateColor, state);
    if (o.phase == game::Phase::Playing) {
        char count[48];
        std::snprintf(count, sizeof(count), cjk ? "信标 %d/%zu" : "beacons %d/%zu", fixed, o.beacons.size());
        dl->AddText(ImVec2(row.x + ImGui::CalcTextSize(state).x, row.y), kText, count);
    }
    const ImVec2 clockSize = ImGui::CalcTextSize(clock);
    dl->AddText(ImVec2(row.x + inner - clockSize.x, row.y),
                o.phase == game::Phase::Playing && o.remaining < 20.0 ? kRed : kText, clock);
    ImGui::Dummy(ImVec2(inner, line));

    // 2. 朝向条：中间是此刻的朝向，刻度跟着转。白点指着落点；落点在身后时贴在边上、变成灰的
    const ImVec2 c0 = ImGui::GetCursorScreenPos();
    constexpr float kCompassHeight = 30.0f;
    const ImVec2 c1(c0.x + inner, c0.y + kCompassHeight);
    dl->AddRectFilled(c0, c1, kPanel, 3.0f);
    const float mid = (c0.x + c1.x) * 0.5f;
    const float half = inner * 0.5f;
    static const char* kDirections[4] = { "N", "E", "S", "W" };
    static const char* kDirectionsCjk[4] = { "北", "东", "南", "西" };
    for (int deg = 0; deg < 360; deg += 15) {
        const double rel = bearing180(static_cast<double>(deg) - o.headingDeg);
        if (std::abs(rel) > 90.0) {
            continue;
        }
        const float x = mid + static_cast<float>(rel / 90.0) * half;
        const bool major = deg % 90 == 0;
        dl->AddLine(ImVec2(x, c1.y - 2.0f), ImVec2(x, c1.y - (major ? 11.0f : 6.0f)), major ? kText : kDim, 1.0f);
        if (major) {
            const char* name = cjk ? kDirectionsCjk[deg / 90] : kDirections[deg / 90];
            const ImVec2 size = ImGui::CalcTextSize(name);
            dl->AddText(ImVec2(x - size.x * 0.5f, c0.y + 3.0f), kText, name);
        }
    }
    dl->AddTriangleFilled(ImVec2(mid - 4.0f, c0.y), ImVec2(mid + 4.0f, c0.y), ImVec2(mid, c0.y + 6.0f), kAmber);
    if (!o.atHome) {
        const bool behind = std::abs(o.homeBearingDeg) > 90.0;
        const float x = mid + static_cast<float>(std::clamp(o.homeBearingDeg, -90.0, 90.0) / 90.0) * half;
        dl->AddCircleFilled(ImVec2(x, c1.y - 6.0f), 3.5f, behind ? kDim : kWhite);
    } else {
        const char* home = cjk ? "落点" : "HOME";
        const ImVec2 size = ImGui::CalcTextSize(home);
        dl->AddText(ImVec2(mid + 7.0f, c1.y - size.y - 2.0f), kText, home);
    }
    dl->AddRect(c0, c1, kBorder, 3.0f);
    ImGui::Dummy(ImVec2(inner, kCompassHeight + 4.0f));

    // 3. 信号计：离最近一个没定位的信标有多近，只给强弱；右侧附一个趋势三角（逼近=琥珀上三角，远离=灰下三角）
    const ImVec2 s0 = ImGui::GetCursorScreenPos();
    constexpr float kCellHeight = 14.0f;
    constexpr float kCellGap = 3.0f;
    constexpr float kLabelWidth = 44.0f;
    constexpr float kTrendWidth = 14.0f;
    const float cells = static_cast<float>(std::max(o.signalMax, 1));
    const float cellWidth = (inner - kLabelWidth - kTrendWidth - kCellGap * (cells - 1.0f)) / cells;
    dl->AddText(ImVec2(s0.x, s0.y), o.allFixed ? kDim : kText, cjk ? "信号" : "SIGNAL");
    for (int i = 0; i < o.signalMax; ++i) {
        const float x = s0.x + kLabelWidth + static_cast<float>(i) * (cellWidth + kCellGap);
        const bool lit = !o.allFixed && i < o.signalBars;
        dl->AddRectFilled(ImVec2(x, s0.y + 1.0f), ImVec2(x + cellWidth, s0.y + kCellHeight - 1.0f),
                          lit ? kAmber : IM_COL32(40, 46, 56, 220), 2.0f);
    }
    const float tx = s0.x + inner - kTrendWidth * 0.5f + 1.0f;
    const float ty = s0.y + kCellHeight * 0.5f;
    if (!o.allFixed && o.signalTrend > 0) {
        dl->AddTriangleFilled(ImVec2(tx, ty - 4.0f), ImVec2(tx - 4.0f, ty + 3.5f), ImVec2(tx + 4.0f, ty + 3.5f), kAmber);
    } else if (!o.allFixed && o.signalTrend < 0) {
        dl->AddTriangleFilled(ImVec2(tx, ty + 4.0f), ImVec2(tx - 4.0f, ty - 3.5f), ImVec2(tx + 4.0f, ty - 3.5f), kDim);
    } else {
        dl->AddCircleFilled(ImVec2(tx, ty), 2.0f, IM_COL32(95, 105, 120, 180));
    }
    ImGui::Dummy(ImVec2(inner, kCellHeight + 4.0f));

    // 4. 轨迹图：北朝上，以自己为中心，每 u 2 点。走过的路按当时的信号着色：路的那一头更亮，
    //    信标就在那一头。画落点、已定位的信标（结束后同时亮出未定位信标）、自己此刻的位置和朝向
    const float side = inner;
    const ImVec2 m0 = ImGui::GetCursorScreenPos();
    const ImVec2 m1(m0.x + side, m0.y + side);
    constexpr float kScale = 2.0f;
    const float cx = (m0.x + m1.x) * 0.5f;
    const float cy = (m0.y + m1.y) * 0.5f;
    const auto toScreen = [&](double mapX, double mapZ) {
        return ImVec2(cx + static_cast<float>((mapX - o.mapX) * kScale),
                      cy - static_cast<float>((mapZ - o.mapZ) * kScale));
    };
    dl->AddRectFilled(m0, m1, IM_COL32(12, 16, 22, 235), 3.0f);
    dl->PushClipRect(m0, m1, true);
    if (data.gameTrail != nullptr) {
        const std::vector<game::TrailPoint>& trail = *data.gameTrail;
        for (size_t i = 1; i < trail.size(); ++i) {
            dl->AddLine(toScreen(trail[i - 1].x, trail[i - 1].z), toScreen(trail[i].x, trail[i].z),
                        signalColor(trail[i - 1].signal), 2.0f);
        }
    }
    const ImVec2 home = toScreen(0.0, 0.0);
    constexpr ImU32 kCyan = IM_COL32(90, 225, 255, 255);
    dl->AddCircleFilled(home, 3.5f, IM_COL32(12, 16, 22, 255));
    dl->AddCircle(home, 4.5f, o.allFixed ? kCyan : kWhite, 0, 2.0f);
    // 已定位的信标：绿实心点带编号；局终（赢/输）也把未定位信标画成琥珀空心圆，按原下标标编号
    static const char* kBeacons[6] = { "A", "B", "C", "D", "E", "F" };
    static const char* kBeaconsCjk[6] = { "甲", "乙", "丙", "丁", "戊", "己" };
    struct MapMarker {
        size_t index = 0;
        ImVec2 pos{};
        bool fixed = false;
    };
    std::array<MapMarker, 16> markers{};
    size_t markerCount = 0;
    const bool ended = o.phase == game::Phase::Won || o.phase == game::Phase::Lost;
    for (size_t i = 0; i < o.beacons.size(); ++i) {
        if (!o.beacons[i].fixed && !ended) {
            continue;
        }
        const ImVec2 at = toScreen(o.beacons[i].mapX, o.beacons[i].mapZ);
        if (o.beacons[i].fixed) {
            dl->AddCircleFilled(at, 4.0f, kGreen);
        } else {
            dl->AddCircleFilled(at, 3.0f, IM_COL32(12, 16, 22, 255));
            dl->AddCircle(at, 4.5f, kAmber, 0, 2.0f);
        }
        if (markerCount < markers.size()) {
            markers[markerCount++] = MapMarker{ i, at, o.beacons[i].fixed };
        }
    }
    const float rad = static_cast<float>(o.headingDeg) * kPi / 180.0f;
    const ImVec2 dir(std::sin(rad), -std::cos(rad));
    const ImVec2 back(cx - dir.x * 4.5f, cy - dir.y * 4.5f);
    dl->AddTriangleFilled(ImVec2(cx + dir.x * 7.5f, cy + dir.y * 7.5f),
                          ImVec2(back.x - dir.y * 4.5f, back.y + dir.x * 4.5f),
                          ImVec2(back.x + dir.y * 4.5f, back.y - dir.x * 4.5f), kWhite);
    dl->PopClipRect();
    dl->AddRect(m0, m1, kBorder, 3.0f);
    for (size_t k = 0; k < markerCount; ++k) {
        // 点在地图里面的才写编号；点已经出了地图的不写，不然字浮在画面上
        const MapMarker& m = markers[k];
        if (m.pos.x < m0.x + 4.0f || m.pos.x > m1.x - 4.0f || m.pos.y < m0.y + 4.0f || m.pos.y > m1.y - 4.0f) {
            continue;
        }
        const char* text = m.index < 6 ? (cjk ? kBeaconsCjk[m.index] : kBeacons[m.index]) : "+";
        const ImVec2 size = ImGui::CalcTextSize(text);
        dl->AddText(ImVec2(std::clamp(m.pos.x + 7.0f, m0.x + 3.0f, m1.x - size.x - 3.0f),
                           std::clamp(m.pos.y - 7.0f, m0.y + 2.0f, m1.y - size.y - 2.0f)),
                    m.fixed ? kGreen : kAmber, text);
    }
    dl->AddText(ImVec2(cx - 4.0f, m0.y + 3.0f), kDim, cjk ? "北" : "N");
    // 比例尺：10 u
    dl->AddLine(ImVec2(m1.x - 6.0f - 10.0f * kScale, m1.y - 8.0f), ImVec2(m1.x - 6.0f, m1.y - 8.0f), kDim, 1.0f);
    ImGui::Dummy(ImVec2(inner, side + 4.0f));

    // 5. 种子和走过的距离；能定位或全部定位完时提示
    const ImVec2 f = ImGui::GetCursorScreenPos();
    char footer[96];
    std::snprintf(footer, sizeof(footer), cjk ? "种子 %llu   走了 %.0f u" : "seed %llu   walked %.0f u",
                  static_cast<unsigned long long>(data.gameSeed), o.distanceWalked);
    dl->AddText(f, kDim, footer);
    ImGui::Dummy(ImVec2(inner, line));
    if (o.fixPrompt) {
        const char* prompt = cjk ? "按 F 定位" : "PRESS F TO FIX";
        const ImVec2 size = ImGui::CalcTextSize(prompt);
        dl->AddText(ImVec2(m0.x + (side - size.x) * 0.5f, f.y + line + 3.0f), kAmber, prompt);
        ImGui::Dummy(ImVec2(inner, size.y + 3.0f));
    } else if (o.phase == game::Phase::Playing && o.allFixed) {
        char homeHint[64];
        std::snprintf(homeHint, sizeof(homeHint),
                      cjk ? "回落点交图 (%.0f u)" : "RETURN HOME (%.0f u)", o.homeDistance);
        const ImVec2 size = ImGui::CalcTextSize(homeHint);
        dl->AddText(ImVec2(m0.x + (side - size.x) * 0.5f, f.y + line + 3.0f), kCyan, homeHint);
        ImGui::Dummy(ImVec2(inner, size.y + 3.0f));
    }
    ImGui::End();
}

// 视口中心的游戏叠层：入梦等待提示、极简测绘准星与望远镜刻度、开局目标引导、以及居中结算浮层。
void Hud::drawGameOverlay(const HudData& data, float displayWidth, float displayHeight) {
    const game::Observation& o = *data.game;
    const bool cjk = m_hasCjkFont;
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    const float cx = displayWidth * 0.5f;
    const float cy = displayHeight * 0.5f;
    constexpr ImU32 kCardBg = IM_COL32(14, 18, 24, 215);
    constexpr ImU32 kCardBorder = IM_COL32(82, 96, 115, 210);
    constexpr ImU32 kText = IM_COL32(236, 242, 248, 245);
    constexpr ImU32 kDim = IM_COL32(165, 176, 192, 235);
    constexpr ImU32 kAmber = IM_COL32(255, 188, 68, 255);
    constexpr ImU32 kGreen = IM_COL32(77, 242, 120, 255);
    constexpr ImU32 kCyan = IM_COL32(92, 226, 255, 255);
    constexpr ImU32 kRed = IM_COL32(255, 96, 82, 255);

    const auto drawCenteredPill = [&](float centerY, const char* title, ImU32 titleColor,
                                      const char* sub1, const char* sub2, ImU32 accent) {
        const ImVec2 tSize = ImGui::CalcTextSize(title);
        const ImVec2 s1Size = sub1 != nullptr ? ImGui::CalcTextSize(sub1) : ImVec2(0.0f, 0.0f);
        const ImVec2 s2Size = sub2 != nullptr ? ImGui::CalcTextSize(sub2) : ImVec2(0.0f, 0.0f);
        const float padX = 20.0f;
        const float padY = 12.0f;
        const float gap = 6.0f;
        const float w = std::max({ tSize.x, s1Size.x, s2Size.x }) + padX * 2.0f;
        float h = padY * 2.0f + tSize.y;
        if (sub1 != nullptr) {
            h += gap + s1Size.y;
        }
        if (sub2 != nullptr) {
            h += gap + s2Size.y;
        }
        // 避免窄窗口（832 pt）下居中卡片碰到右上角的 224 pt 仪器面板：右边界最多到面板左缘留 16 pt
        const float maxRight = displayWidth - 248.0f;
        const float cardCx = (cx + w * 0.5f > maxRight && maxRight > w + 16.0f) ? (maxRight - w * 0.5f) : cx;
        const ImVec2 p0(cardCx - w * 0.5f, centerY - h * 0.5f);
        const ImVec2 p1(cardCx + w * 0.5f, centerY + h * 0.5f);
        dl->AddRectFilled(p0, p1, kCardBg, 6.0f);
        dl->AddRect(p0, p1, kCardBorder, 6.0f, 0, 1.0f);
        dl->AddRectFilled(ImVec2(p0.x + 1.0f, p0.y + 1.0f), ImVec2(p1.x - 1.0f, p0.y + 4.0f), accent, 4.0f);
        float y = p0.y + padY + 2.0f;
        dl->AddText(ImVec2(cardCx - tSize.x * 0.5f, y), titleColor, title);
        y += tSize.y + gap;
        if (sub1 != nullptr) {
            dl->AddText(ImVec2(cardCx - s1Size.x * 0.5f, y), kText, sub1);
            y += s1Size.y + gap;
        }
        if (sub2 != nullptr) {
            dl->AddText(ImVec2(cardCx - s2Size.x * 0.5f, y), kDim, sub2);
        }
    };

    if (o.phase == game::Phase::Armed) {
        drawCenteredPill(cy,
                         cjk ? "正在入梦，等待首帧…" : "ENTERING DREAM — WAITING FOR FIRST FRAME...",
                         kCyan,
                         cjk ? "跟随信号找到 3 座信标并按 F 定位，全部定位后回落点交图"
                             : "Locate 3 beacons by signal (press F to fix), then return home",
                         cjk ? "WASD 移动 · Shift 奔跑 · 鼠标转向 · 右键 2× 望远镜 · R 重开"
                             : "WASD Move · Shift Sprint · Mouse Look · RMB 2x Scope · R Reset",
                         kCyan);
        return;
    }

    if (o.phase == game::Phase::Playing) {
        // 1. 中心测绘准星（可定位时亮琥珀色并附距离；开望远镜时加细目镜刻度与倍率标尺）
        const bool scoped = data.telescopeZoom > 1.15;
        const ImU32 retColor = o.fixPrompt ? kAmber : (scoped ? kCyan : IM_COL32(230, 238, 246, 175));
        const float gap = o.fixPrompt ? 8.0f : (scoped ? 6.0f : 5.0f);
        const float arm = o.fixPrompt ? 10.0f : (scoped ? 18.0f : 7.0f);
        const float thick = o.fixPrompt ? 1.8f : 1.2f;
        dl->AddLine(ImVec2(cx - gap - arm, cy), ImVec2(cx - gap, cy), retColor, thick);
        dl->AddLine(ImVec2(cx + gap, cy), ImVec2(cx + gap + arm, cy), retColor, thick);
        dl->AddLine(ImVec2(cx, cy - gap - arm), ImVec2(cx, cy - gap), retColor, thick);
        dl->AddLine(ImVec2(cx, cy + gap), ImVec2(cx, cy + gap + arm), retColor, thick);
        if (o.fixPrompt) {
            // 四角框住准星，给“可定位”的瞬时视觉确认
            constexpr float b = 18.0f;
            constexpr float c = 6.0f;
            dl->AddLine(ImVec2(cx - b, cy - b), ImVec2(cx - b + c, cy - b), kAmber, 1.8f);
            dl->AddLine(ImVec2(cx - b, cy - b), ImVec2(cx - b, cy - b + c), kAmber, 1.8f);
            dl->AddLine(ImVec2(cx + b, cy - b), ImVec2(cx + b - c, cy - b), kAmber, 1.8f);
            dl->AddLine(ImVec2(cx + b, cy - b), ImVec2(cx + b, cy - b + c), kAmber, 1.8f);
            dl->AddLine(ImVec2(cx - b, cy + b), ImVec2(cx - b + c, cy + b), kAmber, 1.8f);
            dl->AddLine(ImVec2(cx - b, cy + b), ImVec2(cx - b, cy + b - c), kAmber, 1.8f);
            dl->AddLine(ImVec2(cx + b, cy + b), ImVec2(cx + b - c, cy + b), kAmber, 1.8f);
            dl->AddLine(ImVec2(cx + b, cy + b), ImVec2(cx + b, cy + b - c), kAmber, 1.8f);

            char prompt[48];
            if (o.nearestPromptDist >= 0.0) {
                std::snprintf(prompt, sizeof(prompt),
                              cjk ? "按 F 定位  (%.1f u)" : "PRESS F TO FIX  (%.1f u)", o.nearestPromptDist);
            } else {
                std::snprintf(prompt, sizeof(prompt), "%s", cjk ? "按 F 定位" : "PRESS F TO FIX");
            }
            const ImVec2 ps = ImGui::CalcTextSize(prompt);
            const ImVec2 pp(cx - ps.x * 0.5f, cy + 28.0f);
            dl->AddRectFilled(ImVec2(pp.x - 8.0f, pp.y - 3.0f), ImVec2(pp.x + ps.x + 8.0f, pp.y + ps.y + 3.0f),
                              IM_COL32(14, 18, 24, 195), 4.0f);
            dl->AddText(pp, kAmber, prompt);
        }
        if (scoped) {
            // 望远镜目镜刻度与倍率标尺
            const float scopePx = displayHeight * 0.44f;
            for (int tick = -3; tick <= 3; ++tick) {
                if (tick == 0) {
                    continue;
                }
                const float x = cx + static_cast<float>(tick) * 28.0f;
                const float h = (tick % 2 == 0) ? 5.0f : 3.0f;
                dl->AddLine(ImVec2(x, cy - h), ImVec2(x, cy + h), IM_COL32(92, 226, 255, 165), 1.0f);
            }
            char zoomTag[32];
            std::snprintf(zoomTag, sizeof(zoomTag), cjk ? "望远镜 %.1fx" : "SCOPE %.1fx", data.telescopeZoom);
            const ImVec2 zs = ImGui::CalcTextSize(zoomTag);
            // 放在目镜圆内下半部，避开底部开局引导条
            const ImVec2 zp(cx - zs.x * 0.5f, std::min(displayHeight - 66.0f, cy + scopePx * 0.72f));
            dl->AddRectFilled(ImVec2(zp.x - 6.0f, zp.y - 2.0f), ImVec2(zp.x + zs.x + 6.0f, zp.y + zs.y + 2.0f),
                              IM_COL32(12, 16, 22, 190), 3.0f);
            dl->AddText(zp, kCyan, zoomTag);
        }

        // 2. 开局前 7 秒的简洁操作引导（5.5 s 到 7.0 s 平滑淡出）
        if (o.elapsed < 7.0) {
            const float alpha = o.elapsed < 5.5 ? 1.0f : static_cast<float>((7.0 - o.elapsed) / 1.5);
            const uint8_t aText = static_cast<uint8_t>(std::clamp(alpha * 235.0f, 0.0f, 235.0f));
            const uint8_t aBg = static_cast<uint8_t>(std::clamp(alpha * 185.0f, 0.0f, 185.0f));
            const char* hint = cjk
                ? "循信号计找 3 座信标 · 右键 2× 望远镜远眺 · 靠近按 F 定位 · 全部定位后回落点"
                : "Follow signal to 3 beacons · RMB 2x Scope · Press F near beacon · Return home";
            const ImVec2 hs = ImGui::CalcTextSize(hint);
            const ImVec2 hp(cx - hs.x * 0.5f, displayHeight - 36.0f);
            dl->AddRectFilled(ImVec2(hp.x - 10.0f, hp.y - 4.0f), ImVec2(hp.x + hs.x + 10.0f, hp.y + hs.y + 4.0f),
                              IM_COL32(14, 18, 24, aBg), 4.0f);
            dl->AddText(hp, IM_COL32(236, 242, 248, aText), hint);
        }

        // 3. 全部定位完成后的 4 秒顶部归航提示
        if (o.allFixed && o.fixPulseAge >= 0.0 && o.fixPulseAge < 4.0) {
            const float alpha = o.fixPulseAge < 3.0 ? 1.0f : static_cast<float>(4.0 - o.fixPulseAge);
            const uint8_t aText = static_cast<uint8_t>(std::clamp(alpha * 245.0f, 0.0f, 245.0f));
            const uint8_t aBg = static_cast<uint8_t>(std::clamp(alpha * 200.0f, 0.0f, 200.0f));
            const char* backHint = cjk
                ? "全部信标已定位 · 循青白光柱返回落点交图"
                : "ALL BEACONS FIXED — FOLLOW THE CYAN SPIRE BACK HOME";
            const ImVec2 bs = ImGui::CalcTextSize(backHint);
            const ImVec2 bp(cx - bs.x * 0.5f, 24.0f);
            dl->AddRectFilled(ImVec2(bp.x - 12.0f, bp.y - 5.0f), ImVec2(bp.x + bs.x + 12.0f, bp.y + bs.y + 5.0f),
                              IM_COL32(14, 22, 30, aBg), 4.0f);
            dl->AddText(bp, IM_COL32(92, 226, 255, aText), backHint);
        }
        return;
    }

    // 4. 居中结算浮层（Won / Lost）
    int fixedCount = 0;
    for (const game::BeaconView& b : o.beacons) {
        fixedCount += b.fixed ? 1 : 0;
    }
    char clk[8];
    clockText(o.elapsed, clk);
    char stats[128];
    std::snprintf(stats, sizeof(stats),
                  cjk ? "信标 %d/%zu   ·   用时 %s   ·   步距 %.0f u   ·   种子 %llu"
                      : "Beacons %d/%zu   ·   Time %s   ·   Walked %.0f u   ·   Seed %llu",
                  fixedCount, o.beacons.size(), clk, o.distanceWalked,
                  static_cast<unsigned long long>(data.gameSeed));
    const bool won = o.phase == game::Phase::Won;
    drawCenteredPill(displayHeight * 0.36f,
                     won ? (cjk ? "交图成功" : "SURVEY SUBMITTED")
                         : (cjk ? "梦醒时分 · 时间到了" : "DREAM ENDED · TIME UP"),
                     won ? kGreen : kRed,
                     stats,
                     cjk ? "按 R 开启新局  ·  Esc 退出（右上轨迹图已标出全部信标）"
                         : "Press R for New Round  ·  Esc Quit (all beacons shown on map)",
                     won ? kGreen : kRed);
}

void Hud::drawInputOverlay(const HudData& data, float displayWidth, float displayHeight) {
    // 放在右下角，避免和 832x464 窗口里的左上 HUD 栏重叠
    constexpr float kKey = 20.0f;
    constexpr float kGap = 3.0f;
    constexpr float kShiftW = 38.0f;
    constexpr float kMouseBox = 43.0f;
    const float totalW = kShiftW + kGap + (kKey * 3 + kGap * 2) + 8.0f +
                         (kKey * 3 + kGap * 2) + 8.0f + kMouseBox;
    const float totalH = kKey * 2 + kGap;

    ImGui::SetNextWindowPos(ImVec2(displayWidth - 8.0f, displayHeight - 8.0f),
                            ImGuiCond_Always, ImVec2(1.0f, 1.0f));
    ImGui::SetNextWindowBgAlpha(0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(4.0f, 4.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs |
                                   ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                                   ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav;
    if (ImGui::Begin("##InputOverlay", nullptr, flags)) {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 base = ImGui::GetCursorScreenPos();
        const uint16_t k = data.heldKeys;

        // Shift
        drawKeyCap(dl, ImVec2(base.x, base.y + kKey + kGap), ImVec2(kShiftW, kKey),
                   "Shift", (k & wire::keys::kShift) != 0);

        // Q W E / A S D
        const float wasdX = base.x + kShiftW + kGap;
        drawKeyCap(dl, ImVec2(wasdX + 0 * (kKey + kGap), base.y), ImVec2(kKey, kKey), "Q", (k & wire::keys::kQ) != 0);
        drawKeyCap(dl, ImVec2(wasdX + 1 * (kKey + kGap), base.y), ImVec2(kKey, kKey), "W", (k & wire::keys::kW) != 0);
        drawKeyCap(dl, ImVec2(wasdX + 2 * (kKey + kGap), base.y), ImVec2(kKey, kKey), "E", (k & wire::keys::kE) != 0);
        drawKeyCap(dl, ImVec2(wasdX + 0 * (kKey + kGap), base.y + kKey + kGap), ImVec2(kKey, kKey), "A", (k & wire::keys::kA) != 0);
        drawKeyCap(dl, ImVec2(wasdX + 1 * (kKey + kGap), base.y + kKey + kGap), ImVec2(kKey, kKey), "S", (k & wire::keys::kS) != 0);
        drawKeyCap(dl, ImVec2(wasdX + 2 * (kKey + kGap), base.y + kKey + kGap), ImVec2(kKey, kKey), "D", (k & wire::keys::kD) != 0);

        // 方向键
        const float arrX = wasdX + (kKey * 3 + kGap * 2) + 8.0f;
        drawKeyCap(dl, ImVec2(arrX + 1 * (kKey + kGap), base.y), ImVec2(kKey, kKey), "^", (k & wire::keys::kUp) != 0);
        drawKeyCap(dl, ImVec2(arrX + 0 * (kKey + kGap), base.y + kKey + kGap), ImVec2(kKey, kKey), "<", (k & wire::keys::kLeft) != 0);
        drawKeyCap(dl, ImVec2(arrX + 1 * (kKey + kGap), base.y + kKey + kGap), ImVec2(kKey, kKey), "v", (k & wire::keys::kDown) != 0);
        drawKeyCap(dl, ImVec2(arrX + 2 * (kKey + kGap), base.y + kKey + kGap), ImVec2(kKey, kKey), ">", (k & wire::keys::kRight) != 0);

        // 鼠标位移小框
        const float mouseX = arrX + (kKey * 3 + kGap * 2) + 8.0f;
        const ImVec2 m0(mouseX, base.y);
        const ImVec2 m1(mouseX + kMouseBox, base.y + kMouseBox);
        const ImVec2 mc(mouseX + kMouseBox * 0.5f, base.y + kMouseBox * 0.5f);
        dl->AddRectFilled(m0, m1, IM_COL32(18, 22, 28, 175), 3.0f);
        dl->AddRect(m0, m1, IM_COL32(125, 138, 155, 180), 3.0f);
        dl->AddLine(ImVec2(mc.x, m0.y + 4.0f), ImVec2(mc.x, m1.y - 4.0f), IM_COL32(85, 95, 110, 120));
        dl->AddLine(ImVec2(m0.x + 4.0f, mc.y), ImVec2(m1.x - 4.0f, mc.y), IM_COL32(85, 95, 110, 120));
        const float half = kMouseBox * 0.5f - 4.0f;
        const float ox = std::clamp(data.mouseDx / 30.0f, -1.0f, 1.0f) * half;
        const float oy = std::clamp(data.mouseDy / 30.0f, -1.0f, 1.0f) * half;
        const bool moved = std::fabs(data.mouseDx) > 0.1f || std::fabs(data.mouseDy) > 0.1f;
        dl->AddCircleFilled(ImVec2(mc.x + ox, mc.y + oy), moved ? 3.5f : 2.5f,
                            moved ? IM_COL32(68, 200, 255, 255) : IM_COL32(180, 195, 210, 200));

        ImGui::Dummy(ImVec2(totalW, totalH));
    }
    ImGui::End();
    ImGui::PopStyleVar(2);
}

void Hud::linearizeColors(void) {
    ImDrawData* drawData = ImGui::GetDrawData();
    if (drawData == nullptr) {
        return;
    }
    for (int n = 0; n < drawData->CmdListsCount; ++n) {
        ImDrawList* list = drawData->CmdLists[n];
        for (int i = 0; i < list->VtxBuffer.Size; ++i) {
            ImU32& col = list->VtxBuffer[i].col;
            const uint32_t r = m_srgbToLinear[(col >> IM_COL32_R_SHIFT) & 0xFF];
            const uint32_t g = m_srgbToLinear[(col >> IM_COL32_G_SHIFT) & 0xFF];
            const uint32_t b = m_srgbToLinear[(col >> IM_COL32_B_SHIFT) & 0xFF];
            const uint32_t a = (col >> IM_COL32_A_SHIFT) & 0xFF;
            col = (r << IM_COL32_R_SHIFT) | (g << IM_COL32_G_SHIFT) |
                  (b << IM_COL32_B_SHIFT) | (a << IM_COL32_A_SHIFT);
        }
    }
}
