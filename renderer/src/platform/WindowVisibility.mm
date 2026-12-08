// 只在 macOS 上编译。头文件里说了为什么要有它。
#import <Cocoa/Cocoa.h>

#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

#include "platform/WindowVisibility.h"

bool windowHasVisiblePart(GLFWwindow* window) {
    NSWindow* nsWindow = (NSWindow*)glfwGetCocoaWindow(window);
    return (nsWindow.occlusionState & NSWindowOcclusionStateVisible) != 0;
}
