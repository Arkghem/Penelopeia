#include "platform/WindowVisibility.h"

// 不是 macOS 的平台：没有统一的遮挡通知，一律当作可见。
bool windowHasVisiblePart(GLFWwindow*) {
    return true;
}
