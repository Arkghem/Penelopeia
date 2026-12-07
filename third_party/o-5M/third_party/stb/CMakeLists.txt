# stb — header-only utilities (stb_image.h, stb_image_write.h)
#
# Vendored single-header libraries. No sources to compile; consumers must
# define STB_IMAGE_IMPLEMENTATION in exactly one .cpp before including
# <stb_image.h> (done in core/Src/Resources/O5MTextureResource.cpp), and the
# same for STB_IMAGE_WRITE_IMPLEMENTATION and <stb_image_write.h>, which the
# tinygltf implementation includes (done in core/Src/Resources/O5MModelAsset.cpp).
add_library(stb INTERFACE)
target_include_directories(stb INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
