#include "render/BeatDump.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <utility>

#include <stb_image_write.h>

namespace {

std::string fileName(const BeatDump::Info& info) {
    char buf[64];
    static const char* const kSuffix[3] = { "", "_off", "_bg" };
    std::snprintf(buf, sizeof(buf), "beat_%06lld%s.png", static_cast<long long>(info.beat),
                  kSuffix[info.variant < 3 ? info.variant : 0]);
    return buf;
}

} // namespace

BeatDump::BeatDump(std::string dir, int64_t first, int64_t last, uint32_t width, uint32_t height,
                   size_t maxQueued)
    : m_dir(std::move(dir)),
      m_first(first),
      m_last(last),
      m_width(width),
      m_height(height),
      m_maxQueued(maxQueued == 0 ? 1 : maxQueued) {
    if (width == 0 || height == 0) {
        throw std::invalid_argument("BeatDump：画面的尺寸不能是 0");
    }
    const std::filesystem::path dirPath(m_dir);
    if (std::filesystem::exists(dirPath)) {
        if (!std::filesystem::is_directory(dirPath)) {
            throw std::runtime_error("留图的目录不是目录：" + m_dir);
        }
        for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(dirPath)) {
            const std::string name = entry.path().filename().string();
            if (name.starts_with("beat_") || name == "beats.csv") {
                throw std::runtime_error("留图的目录里已经有上一次的留图（" + name + "），换一个目录：" + m_dir);
            }
        }
    } else {
        std::filesystem::create_directories(dirPath);
    }
    m_threads.reserve(kWriters);
    for (size_t i = 0; i < kWriters; ++i) {
        m_threads.emplace_back(&BeatDump::run, this);
    }
}

BeatDump::~BeatDump() {
    try {
        finish();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "留图收尾出错：%s\n", e.what());
    }
}

void BeatDump::push(const Info& info, std::vector<uint8_t>&& rgba) {
    std::unique_lock<std::mutex> lock(m_mutex);
    if (m_queue.size() >= m_maxQueued) {
        ++m_stalls;
        m_hasRoom.wait(lock, [this] { return m_queue.size() < m_maxQueued; });
    }
    m_queue.emplace_back(info, std::move(rgba));
    ++m_pushed;
    lock.unlock();
    m_hasWork.notify_one();
}

void BeatDump::run() {
    for (;;) {
        std::pair<Info, std::vector<uint8_t>> item;
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            m_hasWork.wait(lock, [this] { return !m_queue.empty() || m_closing; });
            if (m_queue.empty()) {
                return;
            }
            item = std::move(m_queue.front());
            m_queue.pop_front();
        }
        m_hasRoom.notify_one();

        const auto begin = std::chrono::steady_clock::now();
        const std::string name = fileName(item.first);
        const size_t bytes = static_cast<size_t>(m_width) * m_height * 4;
        bool ok = item.second.size() == bytes;
        if (ok) {
            ok = stbi_write_png((m_dir + "/" + name).c_str(), static_cast<int>(m_width), static_cast<int>(m_height), 4,
                                item.second.data(), static_cast<int>(m_width) * 4) != 0;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!ok) {
            m_errors.push_back(name + (item.second.size() == bytes ? "：写不出 PNG" : "：像素的个数不对"));
            continue;
        }
        m_writeMs.push_back(ms);
        m_rows.push_back(item.first);
    }
}

void BeatDump::finish() {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_closing = true;
    }
    m_hasWork.notify_all();
    for (std::thread& thread : m_threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }

    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_finished) {
        return;
    }
    m_finished = true;

    std::ofstream csv(m_dir + "/beats.csv", std::ios::trunc);
    if (!csv) {
        throw std::runtime_error("写不出 " + m_dir + "/beats.csv");
    }
    csv << "beat,t_submit_ns,chunk,idx,upload,pose_delta_deg,warp_applied_deg,file\n";
    // 收尾时是按帧槽读的，最后两拍的先后可能倒过来：表里按拍号排，同一拍按上屏的、_off、_bg 的次序
    std::sort(m_rows.begin(), m_rows.end(), [](const Info& a, const Info& b) {
        return a.beat != b.beat ? a.beat < b.beat : a.variant < b.variant;
    });
    for (const Info& r : m_rows) {
        csv << r.beat << ',' << r.submitNs << ',' << r.chunk << ',' << r.idx << ',' << (r.upload ? 1 : 0) << ',';
        if (std::isnan(r.poseDeltaDeg)) {
            csv << ',';
        } else {
            csv << r.poseDeltaDeg << ',';
        }
        csv << r.warpAppliedDeg << ',' << fileName(r) << '\n';
    }
    csv.close();
    if (!csv) {
        throw std::runtime_error("写 " + m_dir + "/beats.csv 没有写完");
    }

    double medianMs = 0.0;
    if (!m_writeMs.empty()) {
        std::vector<double> sorted = m_writeMs;
        std::sort(sorted.begin(), sorted.end());
        medianMs = sorted[sorted.size() / 2];
    }
    std::printf("留图：第 %lld 到 %lld 拍，写了 %zu 张（交来 %llu 张，失败 %zu 张），每张 PNG 中位数 %.1f 毫秒"
                "（%zu 个线程一起写），攒着没写的到了上限 %llu 次；PNG 和 beats.csv 在 %s\n",
                static_cast<long long>(m_first), static_cast<long long>(m_last), m_rows.size(),
                static_cast<unsigned long long>(m_pushed), m_errors.size(), medianMs, kWriters,
                static_cast<unsigned long long>(m_stalls), m_dir.c_str());
    for (const std::string& e : m_errors) {
        std::fprintf(stderr, "留图失败：%s\n", e.c_str());
    }
}
