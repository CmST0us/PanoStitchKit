# studio1211 配方。数值复刻属于版本化配方：这里保留经验证的运算顺序，
# 新的过渡曲线属于新的配方版本，不能就地改写既有参考语义。

add_library(pano_recipe_studio1211 STATIC
    src/multiband_weights.cpp
    src/projection.cpp
    src/seam.cpp
)
add_library(Pano::RecipeStudio1211 ALIAS pano_recipe_studio1211)

target_include_directories(pano_recipe_studio1211
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_recipe_studio1211 PUBLIC Pano::Contracts)
target_compile_features(pano_recipe_studio1211 PUBLIC cxx_std_20)
set_target_properties(pano_recipe_studio1211 PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

# 融合权重的运算顺序是数值契约的一部分：允许编译器把显式的乘加序列
# 重组为 fma 会改变最低位。
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_property(SOURCE src/multiband_weights.cpp
        APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_recipe_multiband tests/test_multiband_weights.cpp)
    target_link_libraries(pano_test_recipe_multiband
        PRIVATE Pano::RecipeStudio1211)
    set_target_properties(pano_test_recipe_multiband PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.multiband
        COMMAND pano_test_recipe_multiband)
    set_tests_properties(recipe.studio1211.multiband PROPERTIES
        TIMEOUT 120 LABELS "modules;recipes")

    add_executable(pano_test_recipe_heading tests/test_heading_math.cpp)
    target_link_libraries(pano_test_recipe_heading
        PRIVATE Pano::RecipeStudio1211)
    set_target_properties(pano_test_recipe_heading PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.heading
        COMMAND pano_test_recipe_heading)
    set_tests_properties(recipe.studio1211.heading PROPERTIES
        TIMEOUT 120 LABELS "modules;recipes")
endif()
