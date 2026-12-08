#pragma once

#include <GLFW/glfw3.h>

// 窗口此刻有没有露出来的部分。
//
// macOS 上，窗口被完全挡住时系统不再按垂直同步归还交换链的图像：渲染循环会空转，
// MoltenVK 上实测每秒 120 次，这些帧没有人看见；窗口重新露出来的时候，获取图像还会卡上
// 最多一秒。所以看不见的拍子不出帧，统计里也要把这段时间区分出来。
// 别的平台上一律当作可见。
bool windowHasVisiblePart(GLFWwindow* window);
