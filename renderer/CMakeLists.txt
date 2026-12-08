cmake_minimum_required(VERSION 3.21)
project(penelopeia_renderer LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "构建类型" FORCE)
endif()

# 渲染器是构建根。o-5M 作为子目录加进来，它自己的回归测试默认不构建；
# 要跑那 7 个测试，按 AGENTS.md 里的命令单独构建 third_party/o-5M。
# SYSTEM：引擎的头文件按系统头文件对待，它的警告不算在渲染器头上。
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/o-5M o5m SYSTEM)

# GLFW：o5m_core 私有地链接它。渲染器只在 main.cpp 里用一次窗口的原生句柄
# （读内容缩放、把窗口提到前面），所以自己也要找到它。
find_package(glfw3 REQUIRED)

# 渲染器的版本号写进 client_session.csv 的 client_build：配置时的 git 短哈希，
# 工作区有没提交的改动时带 -dirty。
find_package(Git QUIET)
set(PENELOPEIA_BUILD "unknown")
if(GIT_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} describe --always --dirty
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..
        OUTPUT_VARIABLE penelopeia_git_describe
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE penelopeia_git_result
        ERROR_QUIET)
    if(penelopeia_git_result EQUAL 0)
        set(PENELOPEIA_BUILD "${penelopeia_git_describe}")
    endif()
endif()

add_executable(penelopeia_renderer
    src/main.cpp
    src/Args.cpp
)
target_include_directories(penelopeia_renderer PRIVATE src)
target_link_libraries(penelopeia_renderer PRIVATE o5m_core glfw)
target_compile_options(penelopeia_renderer PRIVATE -Wall -Wextra)
target_compile_definitions(penelopeia_renderer PRIVATE PENELOPEIA_BUILD="${PENELOPEIA_BUILD}")

# 窗口有没有被挡住：macOS 上问 AppKit，别的平台一律当作可见。
if(APPLE)
    target_sources(penelopeia_renderer PRIVATE src/platform/WindowVisibility.mm)
    target_link_libraries(penelopeia_renderer PRIVATE objc "-Wl,-framework,Cocoa")
else()
    target_sources(penelopeia_renderer PRIVATE src/platform/WindowVisibility.cpp)
endif()
