cmake_minimum_required(VERSION 3.21)
project(penelopeia_renderer LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# GCC（Ubuntu 24.04 默认开 -fstack-clash-protection）的大帧栈探测会破坏异常展开：
# run() 是 6.5 KB 的大帧，所有"初始化完成后抛出的异常"都展开不到 main 的 catch，
# 以 SIGSEGV 收场（对照与定位见 data/metrics/2026-12-30_B10_linux/RESULTS.md）。
# 这是针对不可信输入的加固选项，渲染器不适用，GCC 且 Linux 上关掉。
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND UNIX AND NOT APPLE)
    add_compile_options(-fno-stack-clash-protection)
endif()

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

# 飞行动力学内核（C17）：四旋翼刚体、飞控（外环、角速度的 PID、混合）、风、追尾相机和把它们装起来的外壳。
# 纯数学，不开窗口；追尾相机的输出交给 ClientCamera::drive。
add_library(penelopeia_flight STATIC
    src/flight/Quadrotor.cpp
    src/flight/FlightController.cpp
    src/flight/ChaseCamera.cpp
    src/flight/Wind.cpp
    src/flight/FlightSim.cpp
    src/flight/FlightInput.cpp
)
target_include_directories(penelopeia_flight PUBLIC src)
target_link_libraries(penelopeia_flight PUBLIC glm::glm penelopeia_net)     # 输入用 wire::keys 的位
target_compile_options(penelopeia_flight PRIVATE -Wall -Wextra)

# 从画面解算光照（C19）：每个新神经帧从像素里算一阶球谐的环境光和太阳（亮斑的质心、铺开的程度），时间上指数平滑。
# 纯数学，在 CPU 上算，不开窗口。
add_library(penelopeia_light STATIC
    src/light/ImageLight.cpp
    src/light/SpecCube.cpp
)
target_include_directories(penelopeia_light PUBLIC src)
# 解算在一条工作线程上（light::Worker）。macOS 上不需要额外的库，Linux 上要
find_package(Threads REQUIRED)
target_link_libraries(penelopeia_light PUBLIC glm::glm penelopeia_camera Threads::Threads)
target_compile_options(penelopeia_light PRIVATE -Wall -Wextra)

# 无人机的网格管线（C18）：场景图（RGBA16F 加深度）、glTF 的模型、Cook-Torrance 的管线、桨叶和桨盘。
# 投影和重投影是同一条针孔（penelopeia_camera），网格和贴图来自 o-5M 的资源层（o5m_core）。要显卡。
add_library(penelopeia_drone STATIC
    src/render/DepthTarget.cpp
    src/render/SceneTarget.cpp
    src/render/Drone.cpp
    src/render/PostChain.cpp
    src/render/MotionChain.cpp
)
target_include_directories(penelopeia_drone PUBLIC src)
target_link_libraries(penelopeia_drone PUBLIC o5m_core penelopeia_camera penelopeia_light)
target_compile_options(penelopeia_drone PRIVATE -Wall -Wextra)

add_executable(penelopeia_renderer
    src/main.cpp
    src/Args.cpp
    src/net/Bridge.cpp
    src/render/BeatDump.cpp
    src/video/TextureRing.cpp
    src/render/Composer.cpp
    src/render/PostChain.cpp
    src/render/MotionChain.cpp
    src/render/GpuTimer.cpp
    src/render/Screenshot.cpp
    src/render/WarpTarget.cpp
    src/hud/Hud.cpp
    src/metrics/Metrics.cpp
)
target_include_directories(penelopeia_renderer PRIVATE src)
# penelopeia_video 自己带着 penelopeia_net；stb 来自 o-5M（o5m_core 里已编入 stb_image_write 实现）
target_link_libraries(penelopeia_renderer PRIVATE o5m_core stb imgui glfw penelopeia_video penelopeia_camera
    penelopeia_flight penelopeia_drone)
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
# 飞行：混合器、悬停、爬升和极速的解析解、电机、电池、风、角度和手动两种模式、重新起飞、逐位重放、
# 60 秒随机输入的包线。不开窗口、不用 GPU；对着相机的库核换算和每 0.25 秒的转角。
add_executable(penelopeia_flight_test test/flight_test.cpp)
target_link_libraries(penelopeia_flight_test PRIVATE penelopeia_flight penelopeia_camera)
target_compile_options(penelopeia_flight_test PRIVATE -Wall -Wextra)
# 光照：纯色、渐变对独立的积分、亮斑的方向（帧的位姿转了再量）、指数的衰减、阴天、解算用的时间。不开窗口、不用 GPU。
add_executable(penelopeia_lighting_test test/lighting_test.cpp)
target_link_libraries(penelopeia_lighting_test PRIVATE penelopeia_light penelopeia_camera)
target_compile_options(penelopeia_lighting_test PRIVATE -Wall -Wextra)
# GPU 时间戳：先校准时间戳本身（支持、量纲、开销），再量 Composer 的各个通道。离屏，要显卡。
# 运行时不支持时间戳查询时测试自己跳过。
add_executable(penelopeia_gpu_timer_test
    test/gpu_timer_test.cpp
    src/render/Composer.cpp
    src/render/PostChain.cpp
    src/render/MotionChain.cpp
    src/render/GpuTimer.cpp
    src/render/Screenshot.cpp
    src/video/TextureRing.cpp
)
target_include_directories(penelopeia_gpu_timer_test PRIVATE src)
# Composer 的场景通道要用到场景图（penelopeia_drone）
target_link_libraries(penelopeia_gpu_timer_test PRIVATE o5m_core stb penelopeia_video penelopeia_drone)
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
add_test(NAME flight COMMAND penelopeia_flight_test)
add_test(NAME lighting COMMAND penelopeia_lighting_test)
add_test(NAME framebuffer COMMAND penelopeia_framebuffer_test)
add_test(NAME decoder COMMAND penelopeia_decoder_test ${PENELOPEIA_DECODER_ARGS})
add_test(NAME gpu_timer COMMAND penelopeia_gpu_timer_test)
# 重投影通道（B4）：输入按方向编码颜色的帧，重投影的结果和解析期望逐像素比。离屏，要显卡。
add_executable(penelopeia_warp_test
    test/warp_test.cpp
    src/render/Composer.cpp
    src/render/PostChain.cpp
    src/render/MotionChain.cpp
    src/render/GpuTimer.cpp
    src/render/Screenshot.cpp
    src/render/WarpTarget.cpp
    src/video/TextureRing.cpp
)
target_include_directories(penelopeia_warp_test PRIVATE src)
target_link_libraries(penelopeia_warp_test PRIVATE o5m_core stb penelopeia_video penelopeia_camera penelopeia_drone)
target_compile_options(penelopeia_warp_test PRIVATE -Wall -Wextra)
add_test(NAME warp COMMAND penelopeia_warp_test)

# 逐拍留图（G3 的第 6 步，render/BeatDump.h）。写盘的那一半不开窗口、不用 GPU：后台线程写 PNG 和 beats.csv，
# 攒的到了上限要等。端到端那一半要显卡：渲染器离屏对着假桥接留几十拍，PNG、beats.csv 和 client_frames.csv 对得上
add_executable(penelopeia_beatdump_test test/beatdump_test.cpp src/render/BeatDump.cpp)
target_include_directories(penelopeia_beatdump_test PRIVATE src)
target_link_libraries(penelopeia_beatdump_test PRIVATE o5m_core stb)     # stb_image_write 的实现在 o5m_core 里
target_compile_options(penelopeia_beatdump_test PRIVATE -Wall -Wextra)
add_test(NAME beatdump COMMAND penelopeia_beatdump_test)
add_test(NAME dump_beats COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../mock/test_dump_beats.py)
# 飞行（C17）端到端：渲染器离屏对着假桥接按脚本飞，核 --fly 隐含 --poses、相机的包线、重新起飞和 CSV 的列。要显卡
add_test(NAME flight_play COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../mock/test_flight_play.py)
# B1：暂停和按缓冲深度节流的端到端（对着假桥接，要显卡），约 45 秒
add_test(NAME throttle_play COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../mock/test_throttle_play.py)
# B5：按键到像素的端到端（对着假桥接，要显卡）：两份 CSV 的列、按序号回推的两个延迟和会话的四列对拍，约 20 秒
add_test(NAME key_latency COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../mock/test_key_latency.py)
add_test(NAME startup_play COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../mock/test_startup_play.py)
# 无人机的网格管线（C18）：轮廓对解析的投影、近挡远、棋盘格贴图、对 CPU 的 Cook-Torrance、背景的颜色不变、桨叶和桨盘。
# 模型是测试自己拼的 GLB，不依赖外面的资产。走真的 Composer::draw，离屏，要显卡
add_executable(penelopeia_drone_test
    test/drone_test.cpp
    src/render/Composer.cpp
    src/render/PostChain.cpp
    src/render/MotionChain.cpp
    src/render/GpuTimer.cpp
    src/render/Screenshot.cpp
    src/render/WarpTarget.cpp
    src/video/TextureRing.cpp
)
target_include_directories(penelopeia_drone_test PRIVATE src)
target_link_libraries(penelopeia_drone_test PRIVATE o5m_core stb penelopeia_video penelopeia_camera penelopeia_flight
    penelopeia_drone)
target_compile_options(penelopeia_drone_test PRIVATE -Wall -Wextra)
add_test(NAME drone COMMAND penelopeia_drone_test)
# 后处理链（C20）：色调映射对 CPU、泛光的 7 张小图对 CPU 的同一套采样、能量守恒、背景不变、泛光是 0 时和不开后处理
# 逐字节相同、时间戳。没有无人机，场景通道只画背景。走真的 Composer::draw，离屏，要显卡
add_executable(penelopeia_post_test
    test/post_test.cpp
    src/render/Composer.cpp
    src/render/PostChain.cpp
    src/render/MotionChain.cpp
    src/render/GpuTimer.cpp
    src/render/Screenshot.cpp
    src/render/WarpTarget.cpp
    src/video/TextureRing.cpp
)
target_include_directories(penelopeia_post_test PRIVATE src)
target_link_libraries(penelopeia_post_test PRIVATE o5m_core stb penelopeia_video penelopeia_camera penelopeia_drone)
target_compile_options(penelopeia_post_test PRIVATE -Wall -Wextra)
add_test(NAME post COMMAND penelopeia_post_test)

# 动态模糊（C20 的后半）：背景按旋转的位移和拖影的长度对解析的、无人机（正对着相机的立方体）的拖影对 CPU 的同一套采样、
# 零速度的一拍和不做模糊逐字节相同、时间戳。走真的 Composer::draw，离屏，要显卡
add_executable(penelopeia_motion_test
    test/motion_test.cpp
    src/render/Composer.cpp
    src/render/PostChain.cpp
    src/render/MotionChain.cpp
    src/render/GpuTimer.cpp
    src/render/Screenshot.cpp
    src/render/WarpTarget.cpp
    src/video/TextureRing.cpp
)
target_include_directories(penelopeia_motion_test PRIVATE src)
target_link_libraries(penelopeia_motion_test PRIVATE o5m_core stb penelopeia_video penelopeia_camera penelopeia_drone)
target_compile_options(penelopeia_motion_test PRIVATE -Wall -Wextra)
add_test(NAME motion COMMAND penelopeia_motion_test)

# 溶解噪声（C21）：斜 60 度的板和桨叶留下来的比例对解析的、逐像素对 CPU 的同一套哈希和噪声、丢掉的片元不写深度、
# 关着时走原来的着色器逐字节相同、同一张神经帧图案不变、颗粒对 CPU。走真的 Composer::draw，离屏，要显卡
add_executable(penelopeia_dissolve_test
    test/dissolve_test.cpp
    src/render/Composer.cpp
    src/render/PostChain.cpp
    src/render/MotionChain.cpp
    src/render/GpuTimer.cpp
    src/render/Screenshot.cpp
    src/render/WarpTarget.cpp
    src/video/TextureRing.cpp
)
target_include_directories(penelopeia_dissolve_test PRIVATE src)
target_link_libraries(penelopeia_dissolve_test PRIVATE o5m_core stb penelopeia_video penelopeia_camera penelopeia_drone)
target_compile_options(penelopeia_dissolve_test PRIVATE -Wall -Wextra)
add_test(NAME dissolve COMMAND penelopeia_dissolve_test)
set_tests_properties(dump_beats PROPERTIES ENVIRONMENT "PENELOPEIA_REQUIRE_BINARY=1" TIMEOUT 120)

# 窗口有没有被挡住：macOS 上问 AppKit，别的平台一律当作可见。
if(APPLE)
    target_sources(penelopeia_renderer PRIVATE src/platform/WindowVisibility.mm)
    target_link_libraries(penelopeia_renderer PRIVATE objc "-Wl,-framework,Cocoa")
else()
    target_sources(penelopeia_renderer PRIVATE src/platform/WindowVisibility.cpp)
endif()
