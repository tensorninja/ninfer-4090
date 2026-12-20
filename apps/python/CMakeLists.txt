# In-process Python module over the public Engine. Configure with the interpreter that will import
# it (-DPython_EXECUTABLE) and nanobind's CMake package (-Dnanobind_DIR=$(python -m nanobind
# --cmake_dir)).
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(ninfer_python NB_STATIC module.cpp)
set_target_properties(ninfer_python PROPERTIES OUTPUT_NAME ninfer)
target_include_directories(ninfer_python PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
target_link_libraries(ninfer_python PRIVATE ninfer_serve ninfer_engine ${NINFER_CUDART_TARGET})
# Keep every archive symbol, the static CUDA runtime's included, local to the module so the
# module never resolves to, or interposes on, another copy loaded in the process.
target_link_options(ninfer_python PRIVATE -Wl,--exclude-libs,ALL)

if(BUILD_TESTING)
  add_test(NAME ninfer_python_test
    COMMAND ${Python_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/test_module.py
            ${CMAKE_CURRENT_SOURCE_DIR}/test_module_muse_glimmer.py
            ${CMAKE_CURRENT_SOURCE_DIR}/test_serve.py)
  set_tests_properties(ninfer_python_test PROPERTIES
    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:ninfer_python>")
endif()
