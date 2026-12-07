# The identity-free Qwen4 family: frontend, output semantics and the family Program.
add_subdirectory(impl/frontend)

target_sources(ninfer_engine PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/frontend/frontend.cpp)
target_link_libraries(ninfer_engine PRIVATE ninfer_qwen4_frontend)
target_include_directories(ninfer_engine PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/export)
