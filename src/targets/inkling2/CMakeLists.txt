# The identity-free Inkling 2 family frontend: tokenizer, chat template and output semantics.
# Host-only, so its tests run without a GPU.
add_library(ninfer_inkling2_frontend STATIC
  impl/media/image.cpp
  impl/frontend/chat_template.cpp
  impl/frontend/frontend.cpp
  impl/frontend/output_session.cpp
  impl/frontend/python_json.cpp
  impl/frontend/tokenizer.cpp
  impl/frontend/utf8.cpp)
ninfer_internal_includes(ninfer_inkling2_frontend)
target_link_libraries(ninfer_inkling2_frontend PUBLIC ninfer_text ninfer_sha256 ninfer_runtime_decision ninfer_runtime_embedding PRIVATE ninfer_media_decode)

# Family load-time mechanisms compiled into the engine.
target_sources(ninfer_engine PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/impl/load/frontend_resources.cpp)
target_include_directories(ninfer_engine PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/export)
target_link_libraries(ninfer_engine PRIVATE ninfer_inkling2_frontend)

target_include_directories(ninfer_inkling2_frontend PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/export)
set_source_files_properties(impl/media/image.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
