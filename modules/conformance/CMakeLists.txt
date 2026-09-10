# 契约一致性测试。任何 provider 都应当能复用这一套：它检查的是协议本身
# 的语义，不是某个实现的内部细节。

add_executable(pano_test_conformance_resources test_resources.cpp)
target_link_libraries(pano_test_conformance_resources PRIVATE Pano::Testing)
set_target_properties(pano_test_conformance_resources PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
add_test(NAME conformance.resources
    COMMAND pano_test_conformance_resources)
set_tests_properties(conformance.resources PROPERTIES
    TIMEOUT 120 LABELS "conformance;modules")

add_executable(pano_test_conformance_execution test_execution.cpp)
target_link_libraries(pano_test_conformance_execution
    PRIVATE Pano::Testing Pano::Runtime)
set_target_properties(pano_test_conformance_execution PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
add_test(NAME conformance.execution
    COMMAND pano_test_conformance_execution)
set_tests_properties(conformance.execution PROPERTIES
    TIMEOUT 120 LABELS "conformance;modules")
