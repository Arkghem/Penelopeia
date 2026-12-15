#pragma once

// 逐拍留图（G3 的第 6 步，docs/sessions/G3-位姿与稳定.md）：--dump-beats 起:止:目录。
// 离屏时把第“起”到第“止”拍上屏的画面逐拍读回，写成 PNG，外加一份 beats.csv 当索引：拍号、这一拍的时刻
// （和 client_frames.csv 的 t_submit_ns 相同）、画面上是哪个神经帧、这一拍的重投影。
// 像素由主循环在等过那一拍的 fence 以后交给这里（render/Screenshot.h 的 beatReadback，每个帧槽一份缓冲）；
// PNG 在后台线程里写，压缩一张要几十毫秒，放在主循环里会拖慢节拍。一拍只有 16.7 毫秒，stb 自带的 zlib 压一张
// 832x464 的真帧要 30 到 40 毫秒（12 月 13 日在 Mac 上量的，压到最低的级别也要 31 毫秒），一个线程追不上 60 拍每秒，
// 所以是几个线程一起写，每张图各写各的文件。

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class BeatDump {
public:
    // 留图的时候跟着记下的几样，写进 beats.csv
    struct Info {
        int64_t beat = 0;             // 拍号：从上屏第一个神经帧的那一拍数起，那一拍是 0
        int64_t submitNs = 0;         // 这一拍的时刻，和 client_frames.csv 的 t_submit_ns 相同
        uint32_t chunk = 0;           // 画面上的神经帧
        uint32_t idx = 0;
        bool upload = false;          // 这一拍换了神经帧
        double poseDeltaDeg = 0.0;    // 上屏的这一帧的位姿到玩家相机的转角；位姿未知时是 NaN，CSV 里留空
        double warpAppliedDeg = 0.0;  // 这一拍重投影转了多少度；没重投影是 0
        // 0：上屏的那一张；1：同一拍再画的、关掉某个效果的那一张（--dump-ab-no-motion-blur、--dump-ab-no-dissolve），
        // 文件名带 _off；2：同一拍再画的、不画无人机的那一张（--dump-ab-no-drone，当背景的参照），文件名带 _bg
        uint8_t variant = 0;
    };

    // 目录里已经有留图就抛异常（会盖掉上一遍的）。maxQueued 是手里最多攒几张没写完的：到了上限 push 会等，
    // 那时就拖慢节拍了（窗口比 832x464 大得多、或者机器很慢时才会）。
    BeatDump(std::string dir, int64_t first, int64_t last, uint32_t width, uint32_t height,
             size_t maxQueued = 64);
    ~BeatDump();

    BeatDump(const BeatDump&) = delete;
    BeatDump& operator=(const BeatDump&) = delete;

    bool wants(int64_t beat) const { return beat >= m_first && beat <= m_last; }

    // 把读回来的像素（RGBA，每像素 4 个字节）交给后台线程。攒的到了 maxQueued 张就等它写掉几张：
    // 只是不让内存一直涨，真等上了会拖慢节拍，次数记在 stalls() 里
    void push(const Info& info, std::vector<uint8_t>&& rgba);

    // 等到都写完，写 beats.csv，打一行汇总。析构时也会调；调过一次再调没有事
    void finish();

    // 下面几个 finish() 以后才有意义
    size_t written() const { return m_rows.size(); }
    size_t failed() const { return m_errors.size(); }
    uint64_t stalls() const { return m_stalls; }
    uint64_t pushed() const { return m_pushed; }

    static constexpr size_t kWriters = 4;

private:
    void run();

    std::string m_dir;
    int64_t m_first;
    int64_t m_last;
    uint32_t m_width;
    uint32_t m_height;
    size_t m_maxQueued;

    std::mutex m_mutex;
    std::condition_variable m_hasWork;     // 队列里有了，或者要收工了
    std::condition_variable m_hasRoom;     // 队列从满变成不满
    std::deque<std::pair<Info, std::vector<uint8_t>>> m_queue;
    bool m_closing = false;
    bool m_finished = false;
    uint64_t m_stalls = 0;                 // push 的时候队列是满的，等过
    uint64_t m_pushed = 0;
    std::vector<std::thread> m_threads;    // kWriters 个，跑的都是 run()

    // 写的线程往里加的时候拿着 m_mutex，finish() 里线程都退出了再看
    std::vector<Info> m_rows;
    std::vector<std::string> m_errors;
    std::vector<double> m_writeMs;
};
