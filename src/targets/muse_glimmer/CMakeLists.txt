add_library(ninfer_muse_glimmer_frontend STATIC
  impl/frontend/encoder.cpp
  impl/frontend/frontend.cpp
  impl/frontend/output_session.cpp)
ninfer_internal_includes(ninfer_muse_glimmer_frontend)
target_include_directories(ninfer_muse_glimmer_frontend PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/export)
target_link_libraries(ninfer_muse_glimmer_frontend PUBLIC ninfer_text ninfer_output_stream)

# The family runtime is header templates the package instantiates inside the engine.
target_include_directories(ninfer_engine PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/export)
target_link_libraries(ninfer_engine PRIVATE ninfer_muse_glimmer_frontend)
