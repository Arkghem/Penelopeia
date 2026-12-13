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
# SYSTEM：引擎和 ImGui 的头文件按系统头文件对待，它们的警告不算在渲染器头上。
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/o-5M o5m SYSTEM)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/imgui imgui SYSTEM)

# GLFW：o5m_core 私有地链接它。渲染器要用窗口的原生句柄（判断窗口有没有被挡住），
# 所以自己也要找到它。
# glm：o5m_core 公开地带着它，但下面的相机库不链 o5m_core，所以渲染器自己也要找到它。
# 一个解释器办得到 camera_cpp 要办的事吗（import numpy，引擎源码在的话再从它的目录 import control.py）：
# 结果写进 <out>（ON 或 OFF）。引擎源码不在时只查 numpy，注册不注册另外由引擎源码在不在决定。
function(penelopeia_python_runs_camera out interpreter)
    set(_probe "import numpy")
    if(EXISTS "${PENELOPEIA_ENGINE_CONTROL}")
        set(_probe "import numpy, sys; sys.path.insert(0, '${PENELOPEIA_ENGINE_DIR}'); import lingbot.play.control")
    endif()
    set(_result OFF)
    if(EXISTS "${interpreter}")
        execute_process(COMMAND "${interpreter}" -c "${_probe}"
                        RESULT_VARIABLE _penelopeia_import OUTPUT_QUIET ERROR_QUIET)
        if(_penelopeia_import EQUAL 0)
            set(_result ON)
        endif()
    endif()
    set(${out} "${_result}" PARENT_SCOPE)
endfunction()

find_package(glfw3 REQUIRED)
find_package(glm REQUIRED)
# Python：跑 mock/ 里的测试。相机对拍（camera_cpp）要 numpy 和引擎源码（拿引擎自己的规划器当标准答案）。
# CMake 找解释器默认挑版本最高的：这台 Mac 上是 Homebrew 的 3.15，没有 numpy，那条测试按设计“缺依赖就跳过”，
# ctest 把跳过显示成通过，一直没人发现（12 月 13 日）。所以没有人为指定 Python3_EXECUTABLE 时，先在 PATH 上从前往后
# 找一个办得到 camera_cpp 要办的事的 python3（下面这句 _penelopeia_probe），定在它上面。
set(PENELOPEIA_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/lingbot-world-v2-realtime")
set(PENELOPEIA_ENGINE_CONTROL "${PENELOPEIA_ENGINE_DIR}/lingbot/play/control.py")
if(NOT Python3_EXECUTABLE)
    set(_penelopeia_python "")
    string(REPLACE ":" ";" _penelopeia_path "$ENV{PATH}")
    foreach(_dir IN LISTS _penelopeia_path)
        if(_penelopeia_python)
            break()
        endif()
        foreach(_name python3 python)
            set(_candidate "${_dir}/${_name}")
            if(NOT _penelopeia_python AND EXISTS "${_candidate}")
                penelopeia_python_runs_camera(_penelopeia_candidate_ok "${_candidate}")
                if(_penelopeia_candidate_ok)
                    set(_penelopeia_python "${_candidate}")
                endif()
            endif()
        endforeach()
    endforeach()
    if(_penelopeia_python)
        set(Python3_EXECUTABLE "${_penelopeia_python}" CACHE FILEPATH
            "跑测试的 Python：PATH 上第一个办得到 camera_cpp 要办的事的")
    endif()
    unset(_penelopeia_python)
    unset(_penelopeia_path)
endif()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
message(STATUS "跑测试的 Python：${Python3_EXECUTABLE}")
# 选定的解释器办得到 camera_cpp 要办的事吗：决定它注册不注册
penelopeia_python_runs_camera(PENELOPEIA_PYTHON_RUNS_CAMERA "${Python3_EXECUTABLE}")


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

# 客户端的帧通路里不开窗口、不用 GPU 的部分：抖动缓冲、节拍器、解码、解码线程。
# libjpeg-turbo：Homebrew 的包带 CMake 配置，目标 libjpeg-turbo::turbojpeg；Debian 和 Ubuntu 的包里
# 不一定有这份配置，找不到就用 pkg-config。模块名要各试一次：Debian 和 Ubuntu 的文件叫 turbojpeg.pc，
# Homebrew 和上游的叫 libturbojpeg.pc（pkg_check_modules 的 REQUIRED 对列出的模块是“都要有”，不能当候选）。
# 两种找法都收成 penelopeia_turbojpeg 一个目标。
# 要单独试后面一条路：-DCMAKE_DISABLE_FIND_PACKAGE_libjpeg-turbo=TRUE。
find_package(libjpeg-turbo CONFIG QUIET)
if(TARGET libjpeg-turbo::turbojpeg)
    add_library(penelopeia_turbojpeg ALIAS libjpeg-turbo::turbojpeg)
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(PENELOPEIA_TURBOJPEG QUIET IMPORTED_TARGET turbojpeg)
    if(NOT PENELOPEIA_TURBOJPEG_FOUND)
        pkg_check_modules(PENELOPEIA_TURBOJPEG REQUIRED IMPORTED_TARGET libturbojpeg)
    endif()
    add_library(penelopeia_turbojpeg ALIAS PkgConfig::PENELOPEIA_TURBOJPEG)
endif()
add_library(penelopeia_video STATIC
    src/video/FrameBuffer.cpp
    src/video/Pacer.cpp
    src/video/Decoder.cpp
    src/video/DecodeLoop.cpp
)
target_include_directories(penelopeia_video PUBLIC src)
target_link_libraries(penelopeia_video PUBLIC penelopeia_net penelopeia_turbojpeg)
target_compile_options(penelopeia_video PRIVATE -Wall -Wextra)

# 客户端相机：按键和鼠标变成相机轨迹，再切出每个 chunk 的 4 个相对位姿；引擎相机从 ACK 的回显
# 记下来；重投影的数学（只做旋转）。纯数学，不开窗口。
add_library(penelopeia_camera STATIC
    src/camera/Camera.cpp
    src/camera/EngineTrack.cpp
    src/camera/Reproject.cpp
)
target_include_directories(penelopeia_camera PUBLIC src)
target_link_libraries(penelopeia_camera PUBLIC penelopeia_net glm::glm)
target_compile_options(penelopeia_camera PRIVATE -Wall -Wextra)

# 游戏状态（C3）：信标的布局、信号、显形、定位、计时、胜负、轨迹。纯数学，不开窗口，不依赖 Vulkan。
# 关掉乘加合并：布局只用乘、加和比较，关了以后同一个种子在 Mac 和 Linux 上摆出来逐位相同（game_test 钉着一个）。
add_library(penelopeia_game STATIC
    src/game/Game.cpp
)
target_include_directories(penelopeia_game PUBLIC src)
target_link_libraries(penelopeia_game PUBLIC glm::glm)
target_compile_options(penelopeia_game PRIVATE -Wall -Wextra -ffp-contract=off)

add_executable(penelopeia_renderer
    src/main.cpp
    src/Args.cpp
    src/net/Bridge.cpp
    src/render/BeatDump.cpp
    src/video/TextureRing.cpp
    src/render/Composer.cpp
    src/render/DepthTarget.cpp
    src/render/Foreground.cpp
    src/render/GpuTimer.cpp
    src/render/PostProcess.cpp
    src/render/Screenshot.cpp
    src/render/WarpTarget.cpp
    src/hud/Hud.cpp
    src/metrics/Metrics.cpp
)
target_include_directories(penelopeia_renderer PRIVATE src)
# penelopeia_video 自己带着 penelopeia_net；stb 来自 o-5M（o5m_core 里已编入 stb_image_write 实现）
target_link_libraries(penelopeia_renderer PRIVATE o5m_core stb imgui glfw penelopeia_video penelopeia_camera penelopeia_game)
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
# 节拍器和抖动缓冲：时间由测试给。
add_executable(penelopeia_pacer_test test/pacer_test.cpp)
target_link_libraries(penelopeia_pacer_test PRIVATE penelopeia_video)
target_compile_options(penelopeia_pacer_test PRIVATE -Wall -Wextra)
add_executable(penelopeia_framebuffer_test test/framebuffer_test.cpp)
target_link_libraries(penelopeia_framebuffer_test PRIVATE penelopeia_video)
target_compile_options(penelopeia_framebuffer_test PRIVATE -Wall -Wextra)
# 解码：对照 mock/fixtures/decoder/ 里的参考图，参考图在 git 里。
# 这台 Mac 上有真帧的录制的话，再解 32 帧印出耗时，只是给人看的。
add_executable(penelopeia_decoder_test test/decoder_test.cpp)
target_link_libraries(penelopeia_decoder_test PRIVATE penelopeia_video)
target_compile_options(penelopeia_decoder_test PRIVATE -Wall -Wextra)
set(PENELOPEIA_DECODER_ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../mock/fixtures/decoder)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../data/recordings/g1_lake/frames)
    list(APPEND PENELOPEIA_DECODER_ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../data/recordings/g1_lake)
endif()
# 相机：引擎的单步公式、弹簧、转向的上限、窗口的切法。时间由测试给。
add_executable(penelopeia_camera_test test/camera_test.cpp)
target_link_libraries(penelopeia_camera_test PRIVATE penelopeia_camera)
target_compile_options(penelopeia_camera_test PRIVATE -Wall -Wextra)
# GPU 时间戳：先校准时间戳本身（支持、量纲、开销），再量 Composer 的各个通道。离屏，要显卡。
# 运行时不支持时间戳查询时测试自己跳过。
add_executable(penelopeia_gpu_timer_test
    test/gpu_timer_test.cpp
    src/render/Composer.cpp
    src/render/GpuTimer.cpp
    src/render/Screenshot.cpp
    src/video/TextureRing.cpp
)
target_include_directories(penelopeia_gpu_timer_test PRIVATE src)
target_link_libraries(penelopeia_gpu_timer_test PRIVATE o5m_core stb penelopeia_video)
target_compile_options(penelopeia_gpu_timer_test PRIVATE -Wall -Wextra)

enable_testing()
# 相机那条对拍要引擎源码和 numpy（拿引擎自己的规划器当标准答案），没有就跳过。跳过在 ctest 里显示成通过，
# 所以解释器办不到、或者引擎源码不在时不注册它，配置时警告。其余两条只用标准库。
foreach(name wire net)
    add_test(NAME ${name}_cpp COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../mock/test_${name}_cpp.py)
    set_tests_properties(${name}_cpp PROPERTIES ENVIRONMENT "PENELOPEIA_REQUIRE_BINARY=1")
endforeach()
if(PENELOPEIA_PYTHON_RUNS_CAMERA AND EXISTS "${PENELOPEIA_ENGINE_CONTROL}")
    add_test(NAME camera_cpp COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../mock/test_camera_cpp.py)
    set_tests_properties(camera_cpp PROPERTIES ENVIRONMENT "PENELOPEIA_REQUIRE_BINARY=1")
else()
    message(WARNING
        "camera_cpp 没有注册：${Python3_EXECUTABLE} import 不了 numpy（或者引擎的 control.py），或者引擎源码不在"
        "（${PENELOPEIA_ENGINE_CONTROL}）。前者换一个装了 numpy 的解释器："
        "-DPython3_EXECUTABLE=<路径>；后者先 bridge/fetch_engine.py")
endif()
add_test(NAME pacer COMMAND penelopeia_pacer_test)
add_test(NAME camera COMMAND penelopeia_camera_test)
add_test(NAME framebuffer COMMAND penelopeia_framebuffer_test)
add_test(NAME decoder COMMAND penelopeia_decoder_test ${PENELOPEIA_DECODER_ARGS})
add_test(NAME gpu_timer COMMAND penelopeia_gpu_timer_test)
# 重投影通道（B4）：输入按方向编码颜色的帧，重投影的结果和解析期望逐像素比。离屏，要显卡。
add_executable(penelopeia_warp_test
    test/warp_test.cpp
    src/render/Composer.cpp
    src/render/GpuTimer.cpp
    src/render/Screenshot.cpp
    src/render/WarpTarget.cpp
    src/video/TextureRing.cpp
)
target_include_directories(penelopeia_warp_test PRIVATE src)
target_link_libraries(penelopeia_warp_test PRIVATE o5m_core stb penelopeia_video penelopeia_camera)
target_compile_options(penelopeia_warp_test PRIVATE -Wall -Wextra)
add_test(NAME warp COMMAND penelopeia_warp_test)

# 前景的信标（C1）：轮廓对解析的投影逐像素比，前后关系，半透明，和重投影后的背景对齐。离屏，要显卡。
add_executable(penelopeia_foreground_test
    test/foreground_test.cpp
    src/render/Composer.cpp
    src/render/DepthTarget.cpp
    src/render/Foreground.cpp
    src/render/GpuTimer.cpp
    src/render/Screenshot.cpp
    src/render/WarpTarget.cpp
    src/video/TextureRing.cpp
)
target_include_directories(penelopeia_foreground_test PRIVATE src)
target_link_libraries(penelopeia_foreground_test PRIVATE o5m_core stb penelopeia_video penelopeia_camera)
target_compile_options(penelopeia_foreground_test PRIVATE -Wall -Wextra)
add_test(NAME foreground COMMAND penelopeia_foreground_test)

# 后处理通道（C2）：定位扫描波、低时间呼吸暗角、望远镜目镜遮罩与入梦过渡，逐像素对解析参考。离屏，要显卡。
add_executable(penelopeia_post_test
    test/post_test.cpp
    src/render/Composer.cpp
    src/render/DepthTarget.cpp
    src/render/GpuTimer.cpp
    src/render/PostProcess.cpp
    src/render/Screenshot.cpp
    src/video/TextureRing.cpp
)
target_include_directories(penelopeia_post_test PRIVATE src)
target_link_libraries(penelopeia_post_test PRIVATE o5m_core stb penelopeia_video)
target_compile_options(penelopeia_post_test PRIVATE -Wall -Wextra)
add_test(NAME post COMMAND penelopeia_post_test)

# 游戏状态的单元测试（C3）：布局、信号、显形、定位、胜负、轨迹、重放、坐标换算。时间、位置和按键由测试给
add_executable(penelopeia_game_test test/game_test.cpp)
target_link_libraries(penelopeia_game_test PRIVATE penelopeia_game)
target_compile_options(penelopeia_game_test PRIVATE -Wall -Wextra)
add_test(NAME game COMMAND penelopeia_game_test)
# 整局游戏端到端（C3）：渲染器离屏、脚本的玩家，对着假桥接把赢、超时、两种重开各跑一遍，读 game_session.csv。
# 要显卡；四遍合起来一分半钟左右
add_test(NAME game_play COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../mock/test_game_play.py)
set_tests_properties(game_play PROPERTIES ENVIRONMENT "PENELOPEIA_REQUIRE_BINARY=1" TIMEOUT 600)

# 逐拍留图（G3 的第 6 步，render/BeatDump.h）。写盘的那一半不开窗口、不用 GPU：后台线程写 PNG 和 beats.csv，
# 攒的到了上限要等。端到端那一半要显卡：渲染器离屏对着假桥接留几十拍，PNG、beats.csv 和 client_frames.csv 对得上
add_executable(penelopeia_beatdump_test test/beatdump_test.cpp src/render/BeatDump.cpp)
target_include_directories(penelopeia_beatdump_test PRIVATE src)
target_link_libraries(penelopeia_beatdump_test PRIVATE o5m_core stb)     # stb_image_write 的实现在 o5m_core 里
target_compile_options(penelopeia_beatdump_test PRIVATE -Wall -Wextra)
add_test(NAME beatdump COMMAND penelopeia_beatdump_test)
add_test(NAME dump_beats COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../mock/test_dump_beats.py)
set_tests_properties(dump_beats PROPERTIES ENVIRONMENT "PENELOPEIA_REQUIRE_BINARY=1" TIMEOUT 120)

# 窗口有没有被挡住：macOS 上问 AppKit，别的平台一律当作可见。
if(APPLE)
    target_sources(penelopeia_renderer PRIVATE src/platform/WindowVisibility.mm)
    target_link_libraries(penelopeia_renderer PRIVATE objc "-Wl,-framework,Cocoa")
else()
    target_sources(penelopeia_renderer PRIVATE src/platform/WindowVisibility.cpp)
endif()
