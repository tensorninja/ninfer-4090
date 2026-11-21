# The identity-free Inkling 2 family frontend: tokenizer, chat template and output semantics.
# Host-only, so its tests run without a GPU.
add_library(ninfer_inkling2_frontend STATIC
  impl/frontend/chat_template.cpp
  impl/frontend/output_session.cpp
  impl/frontend/python_json.cpp
  impl/frontend/tokenizer.cpp
  impl/frontend/utf8.cpp)
ninfer_internal_includes(ninfer_inkling2_frontend)
target_link_libraries(ninfer_inkling2_frontend PUBLIC ninfer_text ninfer_sha256)
