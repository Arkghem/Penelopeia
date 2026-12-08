cmake_minimum_required(VERSION 3.21)
project(o5m LANGUAGES C CXX)

# ---------------------------------------------------------------------------
# LSP Supply
# ---------------------------------------------------------------------------
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# C++ Standard
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# glm configuration: GLM_FORCE_DEPTH_ZERO_TO_ONE is a PUBLIC definition of
# o5m_core (see core/CMakeLists.txt), so it reaches every target that links
# o5m_core, inside this tree and outside it.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Regression tests of o5m_core (test/). ON when this tree is built on its own,
# OFF when it is added as a subdirectory.
# ---------------------------------------------------------------------------
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(O5M_TESTS_DEFAULT ON)
else()
    set(O5M_TESTS_DEFAULT OFF)
endif()
option(O5M_BUILD_TESTS "Build the regression tests of o5m_core" ${O5M_TESTS_DEFAULT})

# ---------------------------------------------------------------------------
# Vendored Third-Party Dependencies (header-only: stb, tinygltf)
# ---------------------------------------------------------------------------
add_subdirectory(third_party)

# ---------------------------------------------------------------------------
# System / Package Dependencies
# ---------------------------------------------------------------------------
# Vulkan 与 shaderc 由 core/CMakeLists.txt 自行查找（本引擎单 Vulkan 后端，
# 不存在"可选后端"开关；旧的 O5M_VULKAN option 是死代码，已删除）。

# GLFW3 — window and input management (实时帧循环依赖).
#   vcpkg: ./vcpkg install glfw3
#   Homebrew (macOS): brew install glfw
#   apt (Linux): sudo apt install libglfw3-dev
find_package(glfw3 QUIET)
if(NOT glfw3_FOUND)
    # Some distributions package GLFW as "glfw" (lowercase).
    find_package(glfw QUIET)
endif()
if(NOT glfw3_FOUND AND NOT glfw_FOUND)
    message(FATAL_ERROR
        "GLFW3 not found.\n"
        "Install via vcpkg:  ./vcpkg install glfw3\n"
        "Or via system package manager (brew install glfw / apt install libglfw3-dev)"
    )
endif()

# ---------------------------------------------------------------------------
# Core Library
# ---------------------------------------------------------------------------
# Added AFTER dependency discovery (Vulkan/glfw3/shaderc) so that the
# imported targets they create (Vulkan::Vulkan, shaderc::shaderc_combined)
# are visible to the RHI backends defined in core/.
add_subdirectory(core)

# ---------------------------------------------------------------------------
# Regression tests (ctest)
# ---------------------------------------------------------------------------
if(O5M_BUILD_TESTS)
    enable_testing()

    # 单元测试
    add_executable(resmgr_cycle_test test/resmgr_cycle_test.cpp)
    target_link_libraries(resmgr_cycle_test PRIVATE o5m_core)
    add_test(NAME resmgr_cycle COMMAND resmgr_cycle_test)

    add_executable(rendergraph_tests test/rendergraph_tests.cpp)
    target_link_libraries(rendergraph_tests PRIVATE o5m_core)
    add_test(NAME rendergraph COMMAND rendergraph_tests)

    # 离屏验证程序：只依赖 o5m_core，不开窗口，要一台 Vulkan 设备。
    # 各自建设备、离屏画一帧、读回像素比对；着色器是内嵌的 GLSL，运行时经 shaderc 编译。
    add_executable(rhi_verify test/rhi_verify.cpp)
    target_link_libraries(rhi_verify PRIVATE o5m_core)
    add_test(NAME rhi_verify COMMAND rhi_verify)

    # 纹理资源：上传、采样、sRGB 与线性两张图的读回比对。
    add_executable(tex_verify test/tex_verify.cpp)
    target_link_libraries(tex_verify PRIVATE o5m_core)
    add_test(NAME tex_verify COMMAND tex_verify)

    # 网格资源：手工拼的 GLB（含 uint16 索引）经 glTF 导入后的顶点和索引。
    add_executable(mesh_verify test/mesh_verify.cpp)
    target_link_libraries(mesh_verify PRIVATE o5m_core)
    add_test(NAME mesh_verify COMMAND mesh_verify)

    # 实例、物理设备、逻辑设备和队列的建立（O5MInstance）。离屏，不开窗口。经它建设备时
    # 按设备支持的扩展启用，所以两个运行时上都能跑。
    add_executable(instance_verify test/instance_verify.cpp)
    target_link_libraries(instance_verify PRIVATE o5m_core)
    add_test(NAME instance_verify COMMAND instance_verify)

    # 颜色混合状态（ColorBlend）：四种混合方式各画一张图，读回后逐像素比对。
    add_executable(blend_verify test/blend_verify.cpp)
    target_link_libraries(blend_verify PRIVATE o5m_core)
    add_test(NAME blend_verify COMMAND blend_verify)
endif()
