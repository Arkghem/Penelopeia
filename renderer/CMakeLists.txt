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

# GLFW：o5m_core 私有地链接它。渲染器要用窗口的原生句柄（判断窗口有没有被挡住），
# 所以自己也要找到它。
find_package(glfw3 REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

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

# 协议和连接：渲染器和不开窗口的测试程序共用。
add_library(penelopeia_net STATIC
    src/net/Wire.cpp
    src/net/NetClient.cpp
)
target_include_directories(penelopeia_net PUBLIC src)
target_compile_options(penelopeia_net PRIVATE -Wall -Wextra)

add_executable(penelopeia_renderer
    src/main.cpp
    src/Args.cpp
)
target_include_directories(penelopeia_renderer PRIVATE src)
target_link_libraries(penelopeia_renderer PRIVATE o5m_core glfw penelopeia_net)
target_compile_options(penelopeia_renderer PRIVATE -Wall -Wextra)
target_compile_definitions(penelopeia_renderer PRIVATE PENELOPEIA_BUILD="${PENELOPEIA_BUILD}")

# 两个测试程序由 mock/ 里的 Python 测试驱动，不开窗口。
# 协议的对拍：C++ 这边解码 wire.py 编的消息，wire.py 解码 C++ 编的消息。
add_executable(penelopeia_wire_test test/wire_test.cpp)
target_link_libraries(penelopeia_wire_test PRIVATE penelopeia_net)
target_compile_options(penelopeia_wire_test PRIVATE -Wall -Wextra)
# 连接：对着假桥接连上、收发、退出。
add_executable(penelopeia_net_test test/net_test.cpp)
target_link_libraries(penelopeia_net_test PRIVATE penelopeia_net)
target_compile_options(penelopeia_net_test PRIVATE -Wall -Wextra)

enable_testing()
foreach(name wire net)
    add_test(NAME ${name}_cpp COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../mock/test_${name}_cpp.py)
    set_tests_properties(${name}_cpp PROPERTIES ENVIRONMENT "PENELOPEIA_REQUIRE_BINARY=1")
endforeach()

# 窗口有没有被挡住：macOS 上问 AppKit，别的平台一律当作可见。
if(APPLE)
    target_sources(penelopeia_renderer PRIVATE src/platform/WindowVisibility.mm)
    target_link_libraries(penelopeia_renderer PRIVATE objc "-Wl,-framework,Cocoa")
else()
    target_sources(penelopeia_renderer PRIVATE src/platform/WindowVisibility.cpp)
endif()
