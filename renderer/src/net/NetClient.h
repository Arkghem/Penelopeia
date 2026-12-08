#pragma once

// 到桥接的 TCP 连接。主线程永远不碰 socket：
//   收线程只做 recv、切消息、分发，所以 t_recv 不会被后面的解码和绘制推后；
//   发线程把主线程放进队列的消息写出去。
// 协议是 protocol/PROTOCOL.md：一条连接，长度前缀，第一条是 HELLO。

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "net/Wire.h"

struct NetEvents {
    virtual ~NetEvents() = default;

    // 下面这些都在收线程上调用：要快，不要阻塞。
    virtual void onHello(const wire::Hello&) {}
    virtual void onFrame(wire::Frame&&) {}
    virtual void onStats(const wire::Stats&) {}
    virtual void onAck(const wire::Ack&) {}
    virtual void onLog(const wire::Log&) {}
    virtual void onPong(const wire::Pong&, int64_t /*tNowNs*/) {}
    // 连接断了、对端关了、收到了不合协议的字节。之后不会再有上面这些。
    virtual void onDisconnected() {}
};

class NetClient {
public:
    // 连接，最多等 connectTimeoutMs 毫秒。连不上抛 std::runtime_error，信息里有地址和端口。
    NetClient(const std::string& host, uint16_t port, int connectTimeoutMs = 3000);
    ~NetClient();

    NetClient(const NetClient&) = delete;
    NetClient& operator=(const NetClient&) = delete;

    // 起收、发两个线程。events 要活得比这条连接久。
    void start(NetEvents& events);
    // 先把队列里的消息发完，再关连接、收线程。
    void stop(void);

    bool connected(void) const { return m_connected; }

    // 下面三个只把消息放进队列。CONTROL 在队列里只留最新的一条：云端只关心此刻的按键。
    void sendControl(const wire::Control& control);
    void sendPing(const wire::Ping& ping);
    void sendLog(const std::string& text, uint8_t level = 0);

private:
    struct Outgoing {
        std::vector<uint8_t> bytes;
        bool isControl = false;
    };

    void receiveLoop(void);
    void sendLoop(void);
    bool writeAll(const std::vector<uint8_t>& message);
    // 连接断了的原因，收、发两个线程都可能调用
    void disconnect(const std::string& reason);
    // 调用方已经拿着 m_mutex
    void enqueueLocked(Outgoing&& message);

    int m_fd = -1;
    std::string m_where;
    NetEvents* m_events = nullptr;
    std::thread m_receiveThread;
    std::thread m_sendThread;
    std::atomic<bool> m_connected{ false };
    bool m_stopping = false;

    std::mutex m_mutex;
    std::condition_variable m_wake;
    std::deque<Outgoing> m_queue;
};
