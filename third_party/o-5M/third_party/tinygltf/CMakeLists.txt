# tinygltf — header-only glTF 2.0 loader (tiny_gltf.h) with the nlohmann/json
# single header it includes (json.hpp), from upstream tag v2.9.4.
#
# No sources to compile; consumers must define TINYGLTF_IMPLEMENTATION in
# exactly one .cpp before including <tiny_gltf.h> (done in
# core/Src/Resources/O5MModelAsset.cpp). The same interface target that
# TINYGLTF_HEADER_ONLY=ON produces in the upstream tree.
add_library(tinygltf INTERFACE)
target_include_directories(tinygltf INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
