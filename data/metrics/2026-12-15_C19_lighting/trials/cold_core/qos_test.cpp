#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <pthread.h>
#include <thread>
#include <vector>
#include <glm/glm.hpp>
#include "camera/Reproject.h"
#include "light/ImageLight.h"
int main() {
    uint64_t rng = 7;
    std::vector<uint8_t> rgba(832u * 464u * 4u);
    for (size_t i = 0; i < rgba.size(); i += 4) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        rgba[i] = uint8_t(rng >> 33); rgba[i + 1] = uint8_t(rng >> 40); rgba[i + 2] = uint8_t(rng >> 45); rgba[i + 3] = 255;
    }
    const cam::Intrinsics k = cam::scaledTo(cam::kLakeIntrinsics, 832, 464);
    const light::Config c;
    const auto bench = [&](const char* name, int sleepMs) {
        std::vector<double> ms;
        for (int i = 0; i < 41; ++i) {
            const auto e = light::estimate(rgba.data(), 832, 464, k, glm::dmat3(1.0), c);
            ms.push_back(double(e.nanoseconds) * 1e-6);
            if (sleepMs > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(sleepMs));
            }
        }
        std::sort(ms.begin(), ms.end());
        std::printf("%-44s 中位数 %.3f  最小 %.3f  最大 %.3f\n", name, ms[20], ms.front(), ms.back());
    };
    bench("紧的循环", 0);
    bench("每次睡 60 毫秒", 60);
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    bench("睡 60 毫秒，QoS USER_INITIATED", 60);
    return 0;
}
