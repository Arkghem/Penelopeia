#include "net/NetClient.h"

#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "Clock.h"

namespace {

// 发送队列的上限。正常情况下队列里只有一条 CONTROL 和零星几个 PING；
// 云端不读的时候才会堆起来。
constexpr size_t kQueueLimit = 64;

void closeFd(int& fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

// 不阻塞地连，最多等 timeoutMs 毫秒。失败时说明是哪个地址、什么原因。
int connectTo(const std::string& host, uint16_t port, int timeoutMs) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* list = nullptr;
    const std::string service = std::to_string(port);
    const int resolved = ::getaddrinfo(host.c_str(), service.c_str(), &hints, &list);
    if (resolved != 0) {
        throw std::runtime_error("解析不了地址 " + host + "：" + gai_strerror(resolved));
    }
    std::string lastError = "没有可用的地址";
    int fd = -1;
    for (const addrinfo* address = list; address != nullptr && fd < 0; address = address->ai_next) {
        const int candidate = ::socket(address->ai_family, address->ai_socktype, address->ai_protocol);
        if (candidate < 0) {
            lastError = std::strerror(errno);
            continue;
        }
        const int flags = ::fcntl(candidate, F_GETFL, 0);
        ::fcntl(candidate, F_SETFL, flags | O_NONBLOCK);
        int result = ::connect(candidate, address->ai_addr, address->ai_addrlen);
        if (result != 0 && errno == EINPROGRESS) {
            pollfd waiter{ .fd = candidate, .events = POLLOUT, .revents = 0 };
            const int ready = ::poll(&waiter, 1, timeoutMs);
            if (ready == 1) {
                int error = 0;
                socklen_t size = sizeof(error);
                ::getsockopt(candidate, SOL_SOCKET, SO_ERROR, &error, &size);
                result = error == 0 ? 0 : -1;
                if (error != 0) {
                    errno = error;
                }
            } else {
                if (ready == 0) {
                    errno = ETIMEDOUT;
                }
                result = -1;
            }
        }
        if (result == 0) {
            ::fcntl(candidate, F_SETFL, flags);
            fd = candidate;
            break;
        }
        lastError = std::strerror(errno);
        ::close(candidate);
    }
    ::freeaddrinfo(list);
    if (fd < 0) {
        throw std::runtime_error("连不上 " + host + ":" + service + "：" + lastError);
    }
    return fd;
}

} // namespace

NetClient::NetClient(const std::string& host, uint16_t port, int connectTimeoutMs)
    : m_fd(connectTo(host, port, connectTimeoutMs)), m_where(host + ":" + std::to_string(port)) {
    // 小消息要马上走，不许 Nagle 攒。写入也可能堵住：给个上限，堵久了当连接断了。
    const int nodelay = 1;
    ::setsockopt(m_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#ifdef SO_NOSIGPIPE
    const int nosigpipe = 1;
    ::setsockopt(m_fd, SOL_SOCKET, SO_NOSIGPIPE, &nosigpipe, sizeof(nosigpipe));
#endif
    const timeval sendTimeout{ .tv_sec = 5, .tv_usec = 0 };
    ::setsockopt(m_fd, SOL_SOCKET, SO_SNDTIMEO, &sendTimeout, sizeof(sendTimeout));
}

NetClient::~NetClient() {
    stop();
}

void NetClient::start(NetEvents& events) {
    m_events = &events;
    m_connected = true;
    m_receiveThread = std::thread(&NetClient::receiveLoop, this);
    m_sendThread = std::thread(&NetClient::sendLoop, this);
}

void NetClient::stop(void) {
    {
        const std::lock_guard lock(m_mutex);
        m_stopping = true;
    }
    m_wake.notify_all();
    // 发线程把队列里的发完就退出；最多堵 SO_SNDTIMEO 那么久。
    if (m_sendThread.joinable()) {
        m_sendThread.join();
    }
    if (m_fd >= 0) {
        ::shutdown(m_fd, SHUT_RDWR);
    }
    if (m_receiveThread.joinable()) {
        m_receiveThread.join();
    }
    closeFd(m_fd);
}

void NetClient::sendControl(const wire::Control& control) {
    Outgoing message{ .bytes = wire::encode(control), .isControl = true };
    const std::lock_guard lock(m_mutex);
    for (Outgoing& waiting : m_queue) {
        if (waiting.isControl) {
            waiting.bytes = std::move(message.bytes);
            m_wake.notify_one();
            return;
        }
    }
    enqueueLocked(std::move(message));
}

void NetClient::sendPing(const wire::Ping& ping) {
    const std::lock_guard lock(m_mutex);
    enqueueLocked(Outgoing{ .bytes = wire::encode(ping), .isControl = false });
}

void NetClient::sendLog(const std::string& text, uint8_t level) {
    const std::lock_guard lock(m_mutex);
    enqueueLocked(Outgoing{ .bytes = wire::encode(wire::Log{ .level = level, .text = text }),
                            .isControl = false });
}

void NetClient::enqueueLocked(Outgoing&& message) {
    if (m_queue.size() >= kQueueLimit) {
        // 挤掉最旧的一条不是 CONTROL 的；都是 CONTROL 就不要这条新的
        const auto victim = std::find_if(m_queue.begin(), m_queue.end(),
                                         [](const Outgoing& m) { return !m.isControl; });
        if (victim == m_queue.end()) {
            return;
        }
        m_queue.erase(victim);
    }
    m_queue.push_back(std::move(message));
    m_wake.notify_one();
}

void NetClient::receiveLoop(void) {
    wire::Reader reader;
    std::vector<uint8_t> chunk(64 * 1024);
    std::string failure = "对端关了连接";
    try {
        while (true) {
            const ssize_t received = ::recv(m_fd, chunk.data(), chunk.size(), 0);
            if (received < 0) {
                if (errno == EINTR) {
                    continue;
                }
                failure = std::strerror(errno);
                break;
            }
            if (received == 0) {
                break;
            }
            const int64_t recvNs = nowNs();
            reader.feed(chunk.data(), static_cast<size_t>(received), [&](const uint8_t* payload, size_t size) {
                wire::Message message = wire::decode(payload, size);
                if (const auto* p = std::get_if<wire::Hello>(&message)) {
                    m_events->onHello(*p);
                } else if (auto* p = std::get_if<wire::Frame>(&message)) {
                    p->tRecvNs = recvNs;
                    m_events->onFrame(std::move(*p));
                } else if (const auto* p = std::get_if<wire::Stats>(&message)) {
                    m_events->onStats(*p);
                } else if (const auto* p = std::get_if<wire::Ack>(&message)) {
                    m_events->onAck(*p);
                } else if (const auto* p = std::get_if<wire::Log>(&message)) {
                    m_events->onLog(*p);
                } else if (const auto* p = std::get_if<wire::Pong>(&message)) {
                    m_events->onPong(*p, nowNs());
                }
                // 不认识的类型跳过
            });
        }
    } catch (const std::exception& e) {
        failure = e.what();
    }
    disconnect(failure);
}

void NetClient::sendLoop(void) {
    while (true) {
        Outgoing message;
        {
            std::unique_lock lock(m_mutex);
            m_wake.wait(lock, [&] { return m_stopping || !m_queue.empty(); });
            if (m_queue.empty()) {
                return;
            }
            message = std::move(m_queue.front());
            m_queue.pop_front();
        }
        if (!writeAll(message.bytes)) {
            disconnect(std::string("发送失败：") + std::strerror(errno));
            return;
        }
    }
}

bool NetClient::writeAll(const std::vector<uint8_t>& message) {
    size_t sent = 0;
    while (sent < message.size()) {
#ifdef MSG_NOSIGNAL
        constexpr int flags = MSG_NOSIGNAL;
#else
        constexpr int flags = 0;
#endif
        const ssize_t n = ::send(m_fd, message.data() + sent, message.size() - sent, flags);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

void NetClient::disconnect(const std::string& reason) {
    const bool wasConnected = m_connected.exchange(false);
    if (m_fd >= 0) {
        ::shutdown(m_fd, SHUT_RDWR);
    }
    m_wake.notify_all();
    bool stopping = false;
    {
        // 发了退出标志以后，桥接会先一步关掉连接：这是预料之中的，不算断线
        const std::lock_guard lock(m_mutex);
        stopping = m_stopping;
    }
    if (wasConnected && !stopping) {
        fprintf(stderr, "和 %s 的连接断了：%s\n", m_where.c_str(), reason.c_str());
        m_events->onDisconnected();
    }
}
