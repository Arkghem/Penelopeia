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
    // 注意：initializer_list 的底层临时数组只在"声明即初始化"时才随对象常驻（这里用
    // static const；先声明再赋值的话数组随赋值语句结束销毁，是悬垂的——GCC 的
    // -Winit-list-lifetime 抓出来的，Mac 的 clang 不报所以一直没暴露）。
#if defined(__APPLE__)
    static const std::initializer_list<const char*> monoCandidates = {"/System/Library/Fonts/SFNSMono.ttf"};
    static const std::initializer_list<const char*> cjkCandidates = {
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    };
#elif defined(__linux__)
    // Debian 和 Ubuntu 上常见的几个包：fonts-dejavu-core、fonts-liberation、fonts-noto-cjk、
    // fonts-wqy-microhei、fonts-droid-fallback。ImGui 只认 TrueType 的轮廓，所以不列 Noto 的 .otf。
    // NotoSansCJK-Regular.ttc 取的是第一个字面，汉字都有，个别字的写法偏日式；要简体的字形就用
    // --font-cjk 指定别的字体。
    static const std::initializer_list<const char*> monoCandidates = {
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    };
    static const std::initializer_list<const char*> cjkCandidates = {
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
    // HUD 画在没有深度附件的 rendering 里（合成通道只带一张颜色图）
    vkInfo.PipelineInfoMain.PipelineRenderingCreateInfo.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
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
    const bool flying = data.flight.has_value();
    if (!showPanels && !showInputOverlay && !flying) {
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
    if (showInputOverlay) {
        drawInputOverlay(data, displayW, displayH);
    }
    if (flying) {
        drawFlightPanel(data, displayW);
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
        // 各段：传（上传）、扭（重投影）、景（场景通道，开着无人机时）、合（合成，包括叠层）
        char line[128];
        int used = std::snprintf(line, sizeof line, m_hasCjkFont ? "传 %.3f" : "up %.3f", data.gpuUploadMsP50);
        if (data.hasGpuWarp) {
            used += std::snprintf(line + used, sizeof line - static_cast<size_t>(used),
                                  m_hasCjkFont ? "  扭 %.3f" : "  wrp %.3f", data.gpuWarpMsP50);
        }
        if (data.hasGpuScene) {
            used += std::snprintf(line + used, sizeof line - static_cast<size_t>(used),
                                  m_hasCjkFont ? "  景 %.3f" : "  scn %.3f", data.gpuSceneMsP50);
        }
        if (data.hasGpuMotion) {
            used += std::snprintf(line + used, sizeof line - static_cast<size_t>(used),
                                  m_hasCjkFont ? "  模 %.3f" : "  mtn %.3f", data.gpuMotionMsP50);
        }
        if (data.hasGpuBloom) {
            used += std::snprintf(line + used, sizeof line - static_cast<size_t>(used),
                                  m_hasCjkFont ? "  泛 %.3f" : "  blm %.3f", data.gpuBloomMsP50);
        }
        std::snprintf(line + used, sizeof line - static_cast<size_t>(used), m_hasCjkFont ? "  合 %.3f" : "  cmp %.3f",
                      data.gpuCompositeMsP50);
        ImGui::TextUnformatted(line);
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
                       m_hasCjkFont ? "H HUD  Space 暂停  R 重开  [ ] 钳制  Esc 退出"
                                    : "H HUD  Space Pause  R Reset  [ ] Warp  Esc Quit");

    ImGui::End();
}

void Hud::drawFlightPanel(const HudData& data, float displayWidth) {
    // 右上角的飞行 OSD（C17，--fly）：机体的姿态、速度、高度、油门、电量和追尾相机的状态。它是给玩家看的，
    // 不跟着调试面板走（H 隐藏调试面板时它留着）；--no-hud 时什么都不画。
    constexpr float kPanelWidth = 292.0f;      // 放得下最长的一行（中文标签加两个带符号的数）
    ImGui::SetNextWindowPos(ImVec2(displayWidth - 8.0f, 8.0f), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(kPanelWidth, 0.0f));
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs |
                                   ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                                   ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav;
    if (!ImGui::Begin("##PenelopeiaFlight", nullptr, flags)) {
        ImGui::End();
        return;
    }
    const flight::Telemetry& f = *data.flight;
    const char* deg = m_hasCjkFont ? "\xc2\xb0" : "";
    char line[160];

    // 标题：模式和风力
    const double windSpeed = std::sqrt(f.wind.x * f.wind.x + f.wind.y * f.wind.y);
    std::snprintf(line, sizeof(line), "%s  |  %s %.1f m/s", data.flightManual ? (m_hasCjkFont ? "手动" : "MANUAL")
                                                                             : (m_hasCjkFont ? "角度" : "ANGLE"),
                  m_hasCjkFont ? "风" : "wind", windSpeed);
    ImGui::TextUnformatted(line);
    ImGui::Separator();

    // 航向按罗盘报：0 到 360，北是起飞时的朝向，右转是加。世界系的航向是左转为正，所以取负
    double compass = std::fmod(-f.headingDeg, 360.0);
    if (compass < 0.0) {
        compass += 360.0;
    }
    std::snprintf(line, sizeof(line), m_hasCjkFont ? "航向 %5.1f%s   倾角 %4.1f%s" : "hdg %5.1f%s   tilt %4.1f%s",
                  compass, deg, f.tiltDeg, deg);
    ImGui::TextUnformatted(line);
    std::snprintf(line, sizeof(line), m_hasCjkFont ? "俯仰 %+5.1f%s   横滚 %+5.1f%s" : "pitch %+5.1f%s   roll %+5.1f%s",
                  f.pitchDeg, deg, f.rollDeg, deg);
    ImGui::TextUnformatted(line);
    std::snprintf(line, sizeof(line), m_hasCjkFont ? "速度 %4.2f m/s   升降 %+5.2f" : "spd %4.2f m/s   vs %+5.2f",
                  f.groundSpeed, f.verticalSpeed);
    ImGui::TextUnformatted(line);
    std::snprintf(line, sizeof(line), m_hasCjkFont ? "%s %.2f m" : "%s %.2f m",
                  f.onGround ? (m_hasCjkFont ? "在地" : "AGL") : (m_hasCjkFont ? "离地" : "alt"), f.altitudeM);
    ImGui::TextUnformatted(line);

    // 油门：条是此刻的油门，括号里是悬停要的
    std::snprintf(line, sizeof(line), m_hasCjkFont ? "油门 %3.0f%%   悬停 %3.0f%%" : "thr %3.0f%%   hover %3.0f%%",
                  100.0 * f.throttle, 100.0 * f.hoverThrottle);
    ImGui::TextUnformatted(line);
    ImGui::ProgressBar(static_cast<float>(f.throttle), ImVec2(-1.0f, 8.0f), "");

    // 电机：四个电机推力比例的范围
    std::snprintf(line, sizeof(line), m_hasCjkFont ? "电机 %3.0f%% 到 %3.0f%%" : "motors %3.0f-%3.0f%%",
                  100.0 * f.motorMin, 100.0 * f.motorMax);
    ImGui::TextUnformatted(line);

    // 电池
    std::snprintf(line, sizeof(line), m_hasCjkFont ? "电池 %.1f V  %.1f A  剩 %3.0f%%" : "batt %.1f V  %.1f A  %3.0f%%",
                  f.volts, f.amps, 100.0 * f.battery);
    ImGui::ProgressBar(static_cast<float>(f.battery), ImVec2(-1.0f, 8.0f), "");
    ImGui::TextUnformatted(line);

    ImGui::Separator();
    // 追尾相机的状态
    std::snprintf(line, sizeof(line), m_hasCjkFont ? "相机 %.2f u/s   落后 %.2f m" : "cam %.2f u/s   lag %.2f m",
                  f.cameraSpeedU, f.cameraLagM);
    ImGui::TextUnformatted(line);
    std::snprintf(line, sizeof(line), m_hasCjkFont ? "钳制 速度 %llu   转向 %llu" : "clamps spd %llu   trn %llu",
                  static_cast<unsigned long long>(f.cameraSpeedClamps),
                  static_cast<unsigned long long>(f.cameraTurnClamps));
    ImGui::TextUnformatted(line);

    // 光照（C19）：从上屏的神经帧里解算的环境光和太阳，解算花的时间
    if (data.hasLight) {
        ImGui::Separator();
        std::snprintf(line, sizeof(line), m_hasCjkFont ? "光照 环境 %.2f   斜率 %.2f" : "light env %.2f  slope %.2f",
                      data.lightEnvLum, data.lightEnv1Lum);
        ImGui::TextUnformatted(line);
        std::snprintf(line, sizeof(line), m_hasCjkFont ? "方向光 %.2f   亮斑集中 %.2f%s" : "key %.2f  spot %.2f%s",
                      data.lightSunLum, data.lightConc,
                      data.lightManualSun ? (m_hasCjkFont ? "  手动" : "  manual") : "");
        ImGui::TextUnformatted(line);
        std::snprintf(line, sizeof(line), m_hasCjkFont ? "解算 %.2f ms" : "solve %.2f ms", data.lightMs);
        ImGui::TextUnformatted(line);
        std::snprintf(line, sizeof(line),
                      m_hasCjkFont ? "倍率 环境 ×%.2f  方向光 ×%.2f  （Z/X 环 C/V 太）" : "scale env ×%.2f sun ×%.2f (Z/X env C/V sun)",
                      data.lightAmbientScale, data.lightSunScale);
        ImGui::TextUnformatted(line);
    }
    // 材质的现场旋钮（12 月 16 日）：模型的贴图几乎全非金属、粗糙度 0.76 到 0.99，太哑光时现场调。
    // 和光照的开关无关（--no-image-light 时也生效），开着无人机就印
    if (data.hasDrone) {
        ImGui::Separator();
        std::snprintf(line, sizeof(line),
                      m_hasCjkFont ? "材质 金属 %+0.2f  粗糙 ×%.2f  （B/N 金属 F/G 粗糙）" : "metal %+0.2f  rough ×%.2f  (B/N metal F/G rough)",
                      data.metallicBoost, data.roughnessScale);
        ImGui::TextUnformatted(line);
    }

    ImGui::Separator();
    ImGui::TextColored(ImVec4(0.75f, 0.80f, 0.86f, 0.90f), "%s",
                       m_hasCjkFont ? "鼠标 横滚/俯仰  W/S 油门  A/D 偏航"
                                    : "Mouse roll/pitch  W/S throttle  A/D yaw");
    ImGui::TextColored(ImVec4(0.75f, 0.80f, 0.86f, 0.90f), "%s",
                       m_hasCjkFont ? "M 模式  R 重新起飞  H 调试  Esc 退出"
                                    : "M mode  R takeoff  H debug  Esc Quit");
    ImGui::End();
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
        // 步行：这一拍的鼠标位移。飞行：鼠标摇杆此刻的位置（横滚向右、俯仰向前推是正，往前推时小点往上）。
        const bool flying = data.flight.has_value();
        const float mx = flying ? data.stickRoll * 30.0f : data.mouseDx;
        const float my = flying ? -data.stickPitch * 30.0f : data.mouseDy;
        const float ox = std::clamp(mx / 30.0f, -1.0f, 1.0f) * half;
        const float oy = std::clamp(my / 30.0f, -1.0f, 1.0f) * half;
        const bool moved = std::fabs(mx) > 0.1f || std::fabs(my) > 0.1f;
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
