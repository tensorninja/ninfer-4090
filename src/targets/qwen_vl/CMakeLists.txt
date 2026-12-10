# The Qwen-VL component every Qwen family composes: prompt structure with its MRoPE positions, the
# content-addressed prefix identity, and the Vision tower. It has no identity, binder or Program.
target_sources(ninfer_engine PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/prompt.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/decision_media.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/decision_state.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/prefix_identity.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vision_control.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vision_encoder.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vision_weights.cpp)

target_link_libraries(ninfer_engine PRIVATE ninfer_media_qwen_vl)
