find_package(Python3 REQUIRED COMPONENTS Interpreter)

# This target deliberately receives no src/, CUDA, artifact, kernel, or target
# include root. It proves that the installed product headers stand alone.
add_executable(ninfer_public_api_test test_public_api.cpp)
target_include_directories(ninfer_public_api_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_test(NAME ninfer_public_api_test COMMAND ninfer_public_api_test)

function(ninfer_add_test name)
  cmake_parse_arguments(arg "NEEDS_SOURCE_DIR" "" "SOURCES;LIBRARIES" ${ARGN})
  add_executable(${name} ${arg_SOURCES})
  target_include_directories(${name} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/third_party/utf8proc)
  if(arg_LIBRARIES)
    target_link_libraries(${name} PRIVATE ${arg_LIBRARIES})
  else()
    target_link_libraries(${name} PRIVATE ninfer_core)
  endif()
  if(arg_NEEDS_SOURCE_DIR)
    target_compile_definitions(${name} PRIVATE
      NINFER_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
      NINFER_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}")
  endif()
  add_test(NAME ${name} COMMAND ${name})
endfunction()

function(ninfer_add_op_test name)
  ninfer_add_test(${name} ${ARGN})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${name} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>
      $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  endif()
endfunction()

function(ninfer_add_linear_test name source)
  ninfer_add_op_test(${name}
    SOURCES ${source}
            ops/linear/linear_test_common.cpp
    LIBRARIES ninfer_ops)
endfunction()

function(ninfer_add_fused_linear_test name source common)
  ninfer_add_op_test(${name}
    SOURCES ${source} ${common}
    LIBRARIES ninfer_ops)
endfunction()

# Artifact framing and model-independent runtime contracts.
ninfer_add_test(ninfer_sha256_test
  SOURCES test_sha256.cpp
  LIBRARIES ninfer_sha256)
ninfer_add_test(ninfer_artifact_reader_test
  SOURCES test_ninfer_artifact_reader.cpp
  LIBRARIES ninfer_artifact)
ninfer_add_test(ninfer_inkling2_mini_artifact_test NEEDS_SOURCE_DIR
  SOURCES targets/inkling2_mini/test_artifact.cpp
  LIBRARIES ninfer_artifact)
set_tests_properties(ninfer_inkling2_mini_artifact_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_artifact_materialization_test
  SOURCES test_artifact_materialization.cpp
  LIBRARIES ninfer_artifact)
ninfer_add_test(ninfer_device_test       SOURCES test_device.cpp)
ninfer_add_test(ninfer_decode_graph_test SOURCES test_decode_graph.cpp)
ninfer_add_test(ninfer_tensor_test       SOURCES test_tensor.cpp)
ninfer_add_test(ninfer_arena_test        SOURCES test_arena.cpp)
ninfer_add_test(ninfer_request_memory_test SOURCES test_request_memory.cpp)
ninfer_add_test(ninfer_admission_policy_test SOURCES test_admission_policy.cpp)
ninfer_add_test(ninfer_repetition_guard_test SOURCES test_repetition_guard.cpp)
ninfer_add_test(ninfer_row_commit_test SOURCES test_row_commit.cpp)
ninfer_add_test(ninfer_l1_retention_policy_test SOURCES test_l1_retention_policy.cpp)
ninfer_add_test(ninfer_stable_prefix_flights_test
  SOURCES test_stable_prefix_flights.cpp
  LIBRARIES Threads::Threads)
ninfer_add_test(ninfer_kv_capacity_test SOURCES test_kv_capacity.cpp)
ninfer_add_test(ninfer_vision_mode_test SOURCES test_vision_mode.cpp)
ninfer_add_test(ninfer_lora_reload_test
  SOURCES test_lora_reload.cpp
  LIBRARIES ninfer_runtime_lora ninfer_continuation_cache CUDA::cudart)
ninfer_internal_includes(ninfer_lora_reload_test)

ninfer_add_test(ninfer_continuation_cache_test
  SOURCES test_continuation_cache.cpp
  LIBRARIES ninfer_continuation_cache Threads::Threads)
ninfer_add_test(ninfer_continuation_candidate_selection_test
  SOURCES test_continuation_candidate_selection.cpp
  LIBRARIES ninfer_continuation_cache)
ninfer_add_test(ninfer_cli_options_test
  SOURCES test_cli_options.cpp ${PROJECT_SOURCE_DIR}/apps/cli/options.cpp)
target_include_directories(ninfer_cli_options_test PRIVATE ${PROJECT_SOURCE_DIR}/apps/cli)
ninfer_add_test(ninfer_sampling_defaults_test
  SOURCES test_sampling_defaults.cpp
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_sampling_defaults_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8/export)
if(NINFER_BUILD_QWEN3_8_27B)
  target_include_directories(ninfer_sampling_defaults_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_27b/export)
endif()
if(NINFER_BUILD_QWEN3_6_35B_A3B)
  target_include_directories(ninfer_sampling_defaults_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_35b_a3b/export)
endif()
if(NINFER_BUILD_QWEN4_35B_A3B)
  target_include_directories(ninfer_sampling_defaults_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
endif()
ninfer_add_test(ninfer_kv_cache_test
  SOURCES test_kv_cache.cpp
  LIBRARIES ninfer_core)
ninfer_add_test(ninfer_state_store_test
  SOURCES test_state_store.cpp
  LIBRARIES ninfer_core)
ninfer_add_test(ninfer_gdn_replay_records_test
  SOURCES test_gdn_replay_records.cpp
  LIBRARIES ninfer_core)
set_tests_properties(
  ninfer_artifact_materialization_test
  ninfer_device_test
  ninfer_decode_graph_test
  ninfer_arena_test
  ninfer_request_memory_test
  ninfer_kv_cache_test
  ninfer_state_store_test
  PROPERTIES SKIP_RETURN_CODE 77)
# Family frontend and one opt-in real-artifact prefix/MTP integration test.
if(NINFER_BUILD_QWEN3_8_FAMILY)
ninfer_add_test(ninfer_qwen3_8_frontend_test
  SOURCES targets/qwen3_8/test_frontend.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_qwen3_8_frontend_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8/impl)
ninfer_add_test(ninfer_qwen3_8_tokenizer_real_test
  SOURCES targets/qwen3_8/test_tokenizer_real.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_qwen3_8_tokenizer_real_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8/export
  ${PROJECT_SOURCE_DIR}/src)
set_tests_properties(ninfer_qwen3_8_tokenizer_real_test PROPERTIES SKIP_RETURN_CODE 77)
# Byte-level BPE ids against the Qwen4 reference tokenizer's fixtures, over the shared Qwen vocab.
ninfer_add_test(ninfer_byte_level_bpe_qwen4_test
  SOURCES text/test_byte_level_bpe_qwen4.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_text)
set_tests_properties(ninfer_byte_level_bpe_qwen4_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_decision_layout_real_test
  SOURCES targets/qwen3_8/test_decision_layout_real.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core ninfer_sha256)
target_include_directories(ninfer_qwen3_8_decision_layout_real_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8/export)
set_tests_properties(ninfer_qwen3_8_decision_layout_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_runtime_mechanisms_test
  SOURCES targets/qwen3_8/test_runtime_mechanisms.cpp
  LIBRARIES ninfer_engine ninfer_core)
target_include_directories(ninfer_qwen3_8_runtime_mechanisms_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8/export)
endif()
# Qwen4-35B-A3B on the real artifact, opt-in through NINFER_QWEN4_35B_A3B_WEIGHTS.
if(NINFER_BUILD_QWEN4_35B_A3B)
  ninfer_add_test(ninfer_qwen4_35b_a3b_load_test
    SOURCES targets/qwen4_35b_a3b/test_load.cpp
    LIBRARIES ninfer_engine)
  target_include_directories(ninfer_qwen4_35b_a3b_load_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
  target_link_libraries(ninfer_qwen4_35b_a3b_load_test PRIVATE CUDA::cudart)
  set_tests_properties(ninfer_qwen4_35b_a3b_load_test PROPERTIES SKIP_RETURN_CODE 77)
  # Site table contract always; slot staging opt-in through NINFER_QWEN4_35B_A3B_LORA_{WIDE,NARROW}.
  ninfer_add_test(ninfer_qwen4_35b_a3b_lora_pool_test
    SOURCES targets/qwen4_35b_a3b/test_lora_pool.cpp
    LIBRARIES ninfer_engine)
  target_include_directories(ninfer_qwen4_35b_a3b_lora_pool_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
  target_link_libraries(ninfer_qwen4_35b_a3b_lora_pool_test PRIVATE CUDA::cudart)
  set_tests_properties(ninfer_qwen4_35b_a3b_lora_pool_test PROPERTIES SKIP_RETURN_CODE 77)
  # The Variant's LoRA leaves against their FP64 oracles at the real shapes, on synthetic weights.
  ninfer_add_op_test(ninfer_qwen4_35b_a3b_lora_leaves_test
    SOURCES targets/qwen4_35b_a3b/test_lora_leaves.cpp
    LIBRARIES ninfer_engine)
  ninfer_internal_includes(ninfer_qwen4_35b_a3b_lora_leaves_test)
  target_include_directories(ninfer_qwen4_35b_a3b_lora_leaves_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
  target_link_libraries(ninfer_qwen4_35b_a3b_lora_leaves_test PRIVATE CUDA::cudart)
  ninfer_add_test(ninfer_qwen4_35b_a3b_engine_real_test
    SOURCES targets/qwen4_35b_a3b/test_engine_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_qwen4_35b_a3b_engine_real_test PROPERTIES SKIP_RETURN_CODE 77)
  # Hash resident planes for tools.parity.qwen4_35b_a3b.weight_table.
  add_executable(ninfer_qwen4_35b_a3b_weight_table_runner
    targets/qwen4_35b_a3b/weight_table_runner.cpp)
  ninfer_internal_includes(ninfer_qwen4_35b_a3b_weight_table_runner)
  target_link_libraries(ninfer_qwen4_35b_a3b_weight_table_runner PRIVATE
    ninfer_engine ninfer_sha256 CUDA::cudart)
  ninfer_add_test(ninfer_qwen4_35b_a3b_vision_real_test
    SOURCES targets/qwen4_35b_a3b/test_vision_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_qwen4_35b_a3b_vision_real_test PROPERTIES SKIP_RETURN_CODE 77)
  # Vision dumps for tools/parity/qwen4_35b_a3b/vision.py.
  add_executable(ninfer_qwen4_35b_a3b_vision_runner targets/qwen4_35b_a3b/vision_runner.cpp)
  ninfer_internal_includes(ninfer_qwen4_35b_a3b_vision_runner)
  target_include_directories(ninfer_qwen4_35b_a3b_vision_runner PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
  target_link_libraries(ninfer_qwen4_35b_a3b_vision_runner PRIVATE ninfer_engine CUDA::cudart)
  ninfer_add_test(ninfer_qwen4_35b_a3b_decode_graph_real_test
    SOURCES targets/qwen4_35b_a3b/test_decode_graph_real.cpp
    LIBRARIES ninfer_engine)
  ninfer_internal_includes(ninfer_qwen4_35b_a3b_decode_graph_real_test)
  target_include_directories(ninfer_qwen4_35b_a3b_decode_graph_real_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
  target_link_libraries(ninfer_qwen4_35b_a3b_decode_graph_real_test PRIVATE CUDA::cudart)
  set_tests_properties(ninfer_qwen4_35b_a3b_decode_graph_real_test PROPERTIES SKIP_RETURN_CODE 77)
  ninfer_add_test(ninfer_qwen4_35b_a3b_mtp_real_test
    SOURCES targets/qwen4_35b_a3b/test_mtp_real.cpp
    LIBRARIES ninfer_engine)
  ninfer_internal_includes(ninfer_qwen4_35b_a3b_mtp_real_test)
  target_include_directories(ninfer_qwen4_35b_a3b_mtp_real_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
  target_link_libraries(ninfer_qwen4_35b_a3b_mtp_real_test PRIVATE CUDA::cudart)
  set_tests_properties(ninfer_qwen4_35b_a3b_mtp_real_test PROPERTIES SKIP_RETURN_CODE 77)
  ninfer_add_test(ninfer_qwen4_35b_a3b_continuation_real_test NEEDS_SOURCE_DIR
    SOURCES targets/qwen4_35b_a3b/test_continuation_real.cpp
    LIBRARIES ninfer_engine)
  ninfer_internal_includes(ninfer_qwen4_35b_a3b_continuation_real_test)
  target_include_directories(ninfer_qwen4_35b_a3b_continuation_real_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
  target_link_libraries(ninfer_qwen4_35b_a3b_continuation_real_test PRIVATE CUDA::cudart)
  set_tests_properties(ninfer_qwen4_35b_a3b_continuation_real_test PROPERTIES SKIP_RETURN_CODE 77)
  ninfer_add_test(ninfer_qwen4_35b_a3b_reload_real_test
    SOURCES targets/qwen4_35b_a3b/test_reload_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_qwen4_35b_a3b_reload_real_test PROPERTIES SKIP_RETURN_CODE 77)

  ninfer_add_test(ninfer_qwen4_35b_a3b_suspend_real_test
    SOURCES targets/qwen4_35b_a3b/test_suspend_real.cpp targets/sticky_fault.cu
    LIBRARIES ninfer_engine CUDA::cudart)
  target_link_options(ninfer_qwen4_35b_a3b_suspend_real_test PRIVATE
    LINKER:--wrap=cudaGraphLaunch,--wrap=cudaStreamEndCapture,--wrap=cudaGraphInstantiate)
  set_tests_properties(ninfer_qwen4_35b_a3b_suspend_real_test PROPERTIES SKIP_RETURN_CODE 77)

  # Generative LoRA: zero/linearity logits through the Program, MTP mixed batches, prefix and
  # slot scoping through the Engine.
  ninfer_add_test(ninfer_qwen4_35b_a3b_lora_real_test
    SOURCES targets/qwen4_35b_a3b/test_engine_lora_real.cpp
    LIBRARIES ninfer_engine)
  ninfer_internal_includes(ninfer_qwen4_35b_a3b_lora_real_test)
  target_include_directories(ninfer_qwen4_35b_a3b_lora_real_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
  target_link_libraries(ninfer_qwen4_35b_a3b_lora_real_test PRIVATE CUDA::cudart)
  set_tests_properties(ninfer_qwen4_35b_a3b_lora_real_test PROPERTIES SKIP_RETURN_CODE 77)
  # Decisions through the public Engine: packed vs alone, long branches, question images,
  # L1/L2 state reuse, admission merging, and chat under MTP beside decisions.
  ninfer_add_test(ninfer_qwen4_35b_a3b_decision_real_test
    SOURCES targets/qwen4_35b_a3b/test_engine_decision_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_qwen4_35b_a3b_decision_real_test PROPERTIES SKIP_RETURN_CODE 77)
  ninfer_add_test(ninfer_qwen4_35b_a3b_embedding_real_test
    SOURCES targets/qwen4_35b_a3b/test_engine_embedding_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_qwen4_35b_a3b_embedding_real_test PROPERTIES SKIP_RETURN_CODE 77)
  ninfer_add_test(ninfer_qwen4_35b_a3b_logprobs_real_test
    SOURCES targets/qwen4_35b_a3b/test_engine_logprobs_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_qwen4_35b_a3b_logprobs_real_test PROPERTIES SKIP_RETURN_CODE 77)
  # Every-position logits for tools.parity.qwen4_35b_a3b.quality (not a ctest).
  add_executable(ninfer_qwen4_35b_a3b_quality_runner targets/qwen4_35b_a3b/quality_runner.cpp)
  ninfer_internal_includes(ninfer_qwen4_35b_a3b_quality_runner)
  target_include_directories(ninfer_qwen4_35b_a3b_quality_runner PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
  target_link_libraries(ninfer_qwen4_35b_a3b_quality_runner PRIVATE ninfer_engine CUDA::cudart)
  # Decision readout hidden vectors for tools.parity.qwen4_35b_a3b.decision (not a ctest).
  add_executable(ninfer_qwen4_35b_a3b_decision_runner targets/qwen4_35b_a3b/decision_runner.cpp)
  ninfer_internal_includes(ninfer_qwen4_35b_a3b_decision_runner)
  target_include_directories(ninfer_qwen4_35b_a3b_decision_runner PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
  target_link_libraries(ninfer_qwen4_35b_a3b_decision_runner PRIVATE ninfer_engine CUDA::cudart)
  # Embedding head outputs and hidden vectors for tools.parity.qwen4_35b_a3b.embedding.
  add_executable(ninfer_qwen4_35b_a3b_embedding_runner targets/qwen4_35b_a3b/embedding_runner.cpp)
  ninfer_internal_includes(ninfer_qwen4_35b_a3b_embedding_runner)
  target_include_directories(ninfer_qwen4_35b_a3b_embedding_runner PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
  target_link_libraries(ninfer_qwen4_35b_a3b_embedding_runner PRIVATE ninfer_engine CUDA::cudart)
endif()
# Inkling 2 family frontend: host-only, opt-in through NINFER_INKLING2_CHECKPOINT.
if(NINFER_BUILD_INKLING2_MINI)
  ninfer_add_test(ninfer_inkling2_image_test SOURCES targets/inkling2/test_image.cpp LIBRARIES ninfer_inkling2_frontend)
  target_compile_options(ninfer_inkling2_image_test PRIVATE -ffp-contract=off)
  add_executable(ninfer_inkling2_vision_runner targets/inkling2_mini/test_vision.cpp)
  ninfer_internal_includes(ninfer_inkling2_vision_runner)
  target_link_libraries(ninfer_inkling2_vision_runner PRIVATE ninfer_ops ninfer_inkling2_frontend ninfer_artifact)
  add_test(NAME ninfer_inkling2_vision_parity COMMAND ${Python3_EXECUTABLE} -m tools.parity.inkling2_mini.vision $<TARGET_FILE:ninfer_inkling2_vision_runner>)
  set_tests_properties(ninfer_inkling2_vision_parity PROPERTIES WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} SKIP_RETURN_CODE 77)
  ninfer_add_test(ninfer_inkling2_frontend_test
    SOURCES targets/inkling2/test_frontend.cpp
    NEEDS_SOURCE_DIR
    LIBRARIES ninfer_inkling2_frontend ninfer_inkling_tool_call_parser)
  set_tests_properties(ninfer_inkling2_frontend_test PROPERTIES SKIP_RETURN_CODE 77)
  ninfer_add_test(ninfer_inkling2_decision_layout_real_test
    SOURCES targets/inkling2/test_decision_layout_real.cpp
    LIBRARIES ninfer_inkling2_frontend)
  set_tests_properties(ninfer_inkling2_decision_layout_real_test PROPERTIES SKIP_RETURN_CODE 77)
  ninfer_add_test(ninfer_inkling_tool_call_parser_test
    SOURCES test_inkling_tool_call_parser.cpp
    LIBRARIES ninfer_inkling_tool_call_parser)
  # Real-artifact package load, opt-in through NINFER_INKLING2_MINI_WEIGHTS.
  ninfer_add_test(ninfer_inkling2_mini_load_test
    SOURCES targets/inkling2_mini/test_load.cpp
    LIBRARIES ninfer_engine)
  target_include_directories(ninfer_inkling2_mini_load_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/inkling2/export
    ${PROJECT_SOURCE_DIR}/src/targets/inkling2_mini/export)
  target_link_libraries(ninfer_inkling2_mini_load_test PRIVATE CUDA::cudart)
  set_tests_properties(ninfer_inkling2_mini_load_test PROPERTIES SKIP_RETURN_CODE 77)
  # Program qualification against the reference oracle's fixtures, opt-in through
  # NINFER_INKLING2_MINI_WEIGHTS and NINFER_INKLING2_MINI_FIXTURES.
  ninfer_add_test(ninfer_inkling2_mini_program_parity_test
    SOURCES targets/inkling2_mini/test_program_parity.cpp
    LIBRARIES ninfer_engine)
  target_include_directories(ninfer_inkling2_mini_program_parity_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/inkling2/export
    ${PROJECT_SOURCE_DIR}/src/targets/inkling2_mini/export)
  target_link_libraries(ninfer_inkling2_mini_program_parity_test PRIVATE CUDA::cudart)
  set_tests_properties(ninfer_inkling2_mini_program_parity_test PROPERTIES SKIP_RETURN_CODE 77)
  # DSpark round qualification: draft logits against the drafter oracle's fixture and verify-span
  # call invariance, opt-in through NINFER_INKLING2_MINI_WEIGHTS and NINFER_INKLING2_MINI_FIXTURES.
  ninfer_add_test(ninfer_inkling2_mini_dspark_test
    SOURCES targets/inkling2_mini/test_dspark.cpp
    LIBRARIES ninfer_engine)
  target_include_directories(ninfer_inkling2_mini_dspark_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/inkling2/export
    ${PROJECT_SOURCE_DIR}/src/targets/inkling2_mini/export)
  target_link_libraries(ninfer_inkling2_mini_dspark_test PRIVATE CUDA::cudart)
  set_tests_properties(ninfer_inkling2_mini_dspark_test PROPERTIES SKIP_RETURN_CODE 77)
  # Real-artifact Engine route, opt-in through NINFER_INKLING2_MINI_WEIGHTS.
  ninfer_add_test(ninfer_inkling2_mini_engine_real_test
    SOURCES targets/inkling2_mini/test_engine_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_inkling2_mini_engine_real_test PROPERTIES SKIP_RETURN_CODE 77)
  # Token log probabilities, opt-in through NINFER_INKLING2_MINI_WEIGHTS (and
  # NINFER_INKLING2_MINI_LORA_TRAINED for mixed base and adapter lanes).
  ninfer_add_test(ninfer_inkling2_mini_logprobs_real_test
    SOURCES targets/inkling2_mini/test_engine_logprobs_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_inkling2_mini_logprobs_real_test PROPERTIES SKIP_RETURN_CODE 77)
  ninfer_add_test(ninfer_inkling2_mini_vision_real_test
    SOURCES targets/inkling2_mini/test_vision_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_inkling2_mini_vision_real_test PROPERTIES SKIP_RETURN_CODE 77)
  # LoRA through the public Engine, opt-in through NINFER_INKLING2_MINI_WEIGHTS and
  # NINFER_INKLING2_MINI_LORA_{ZERO,ATTN,MOE,ALL}.
  ninfer_add_test(ninfer_inkling2_mini_lora_real_test
    SOURCES targets/inkling2_mini/test_engine_lora_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_inkling2_mini_lora_real_test PROPERTIES SKIP_RETURN_CODE 77)
  # System One decisions through the public Engine, opt-in through NINFER_INKLING2_MINI_WEIGHTS
  # and NINFER_INKLING2_MINI_LORA_DECISION.
  ninfer_add_test(ninfer_inkling2_mini_decision_real_test
    SOURCES targets/inkling2_mini/test_engine_decision_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_inkling2_mini_decision_real_test PROPERTIES SKIP_RETURN_CODE 77)
  ninfer_add_test(ninfer_inkling2_mini_embedding_real_test
    SOURCES targets/inkling2_mini/test_engine_embedding_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_inkling2_mini_embedding_real_test PROPERTIES SKIP_RETURN_CODE 77)
  # Pool identity and slot staging, opt-in through NINFER_INKLING2_MINI_LORA_{ATTN,EXPERTS}.
  ninfer_add_test(ninfer_inkling2_mini_lora_pool_test
    SOURCES targets/inkling2_mini/test_lora_pool.cpp
    LIBRARIES ninfer_engine)
  target_include_directories(ninfer_inkling2_mini_lora_pool_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/inkling2/export
    ${PROJECT_SOURCE_DIR}/src/targets/inkling2_mini/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_27b/export)
  target_link_libraries(ninfer_inkling2_mini_lora_pool_test PRIVATE CUDA::cudart)
  set_tests_properties(ninfer_inkling2_mini_lora_pool_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
if(NINFER_BUILD_QWEN3_8_27B)
  ninfer_add_test(ninfer_qwen3_8_27b_prefix_real_test
  SOURCES targets/qwen3_8_27b/test_engine_prefix_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_prefix_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_growth_admission_real_test
  SOURCES targets/qwen3_8_27b/test_engine_growth_admission_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_growth_admission_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_lora_real_test
  SOURCES targets/qwen3_8_27b/test_engine_lora_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_lora_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_decision_real_test
  SOURCES targets/qwen3_8_27b/test_engine_decision_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_decision_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_embedding_real_test
  SOURCES targets/qwen3_8_27b/test_engine_embedding_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_embedding_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_dflash_real_test
  SOURCES targets/qwen3_8_27b/test_engine_dflash_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_dflash_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_logprobs_real_test
  SOURCES targets/qwen3_8_27b/test_engine_logprobs_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_8_27b_logprobs_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_load_plan_test
  SOURCES targets/qwen3_8_27b/test_load_plan.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_qwen3_8_27b_load_plan_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_27b/export)
target_link_libraries(ninfer_qwen3_8_27b_load_plan_test PRIVATE CUDA::cudart)
  set_tests_properties(ninfer_qwen3_8_27b_load_plan_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_8_27b_lora_pool_test
  SOURCES targets/qwen3_8_27b/test_lora_pool.cpp
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_qwen3_8_27b_lora_pool_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_27b/export)
target_link_libraries(ninfer_qwen3_8_27b_lora_pool_test PRIVATE CUDA::cudart)
  set_tests_properties(ninfer_qwen3_8_27b_lora_pool_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
if(NINFER_BUILD_QWEN3_6_35B_A3B)
  ninfer_add_test(ninfer_qwen3_6_35b_a3b_real_test
  SOURCES targets/qwen3_6_35b_a3b/test_engine_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_6_35b_a3b_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_6_35b_a3b_dflash_real_test
  SOURCES targets/qwen3_6_35b_a3b/test_engine_dflash_real.cpp
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen3_6_35b_a3b_dflash_real_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test(ninfer_qwen3_6_35b_a3b_dflash_load_plan_test
  SOURCES targets/qwen3_6_35b_a3b/test_dflash_load_plan.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_qwen3_6_35b_a3b_dflash_load_plan_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8/export
  ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_35b_a3b/export)
target_link_libraries(ninfer_qwen3_6_35b_a3b_dflash_load_plan_test PRIVATE CUDA::cudart)
set_tests_properties(ninfer_qwen3_6_35b_a3b_dflash_load_plan_test
  PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Product protocol contracts.
ninfer_add_test(ninfer_openai_schema_test
  SOURCES test_openai_schema.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_adapter_schema_test
  SOURCES test_adapter_schema.cpp
  LIBRARIES ninfer_openai_schema)
# Model discovery is checked against each registered package's declared identity and limits.
if(NINFER_BUILD_QWEN3_8_FAMILY)
  target_include_directories(ninfer_openai_schema_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8/export)
endif()
if(NINFER_BUILD_QWEN3_8_27B)
  target_include_directories(ninfer_openai_schema_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_27b/export)
endif()
if(NINFER_BUILD_QWEN3_6_35B_A3B)
  target_include_directories(ninfer_openai_schema_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_6_35b_a3b/export)
endif()
if(NINFER_BUILD_INKLING2_MINI)
  target_include_directories(ninfer_openai_schema_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/inkling2/export
    ${PROJECT_SOURCE_DIR}/src/targets/inkling2_mini/export)
endif()
if(NINFER_BUILD_QWEN4_35B_A3B)
  target_include_directories(ninfer_openai_schema_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
endif()
ninfer_add_test(ninfer_responses_schema_test
  SOURCES test_responses_schema.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_serve_metrics_test
  SOURCES test_serve_metrics.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_response_store_test
  SOURCES test_response_store.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_responses_state_test
  SOURCES test_responses_state.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_responses_transport_test
  SOURCES test_responses_transport.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_anthropic_schema_test
  SOURCES test_anthropic_schema.cpp
  LIBRARIES ninfer_serve)
if(NINFER_BUILD_QWEN4_35B_A3B)
  target_include_directories(ninfer_anthropic_schema_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export)
endif()
ninfer_add_test(ninfer_tool_call_parser_test
  SOURCES test_tool_call_parser.cpp
  LIBRARIES ninfer_serve)
# Qwen4 efforts, native tool calls and stop strings on the checkpoint tokenizer
# (NINFER_QWEN4_TOKENIZER_DIR).
if(NINFER_BUILD_QWEN4_35B_A3B)
  ninfer_add_test(ninfer_qwen4_serving_output_test
    SOURCES targets/qwen4/test_serving_output.cpp
    NEEDS_SOURCE_DIR
    LIBRARIES ninfer_serve)
  target_include_directories(ninfer_qwen4_serving_output_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export)
  set_tests_properties(ninfer_qwen4_serving_output_test PROPERTIES SKIP_RETURN_CODE 77)
  # Encoder and output parser against the reference encoder and detector fixtures.
  ninfer_add_test(ninfer_qwen4_frontend_test
    SOURCES targets/qwen4/test_frontend.cpp
    NEEDS_SOURCE_DIR
    LIBRARIES ninfer_serve)
  target_include_directories(ninfer_qwen4_frontend_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export)
  set_tests_properties(ninfer_qwen4_frontend_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
if(NINFER_BUILD_MUSE_GLIMMER_FAMILY)
  ninfer_add_test(ninfer_muse_glimmer_frontend_test
    SOURCES targets/muse_glimmer/test_frontend.cpp
    NEEDS_SOURCE_DIR
    LIBRARIES ninfer_muse_glimmer_frontend)
  set_tests_properties(ninfer_muse_glimmer_frontend_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
if(NINFER_BUILD_MUSE_GLIMMER_1_5_30B)
  # Real-artifact load; NINFER_MUSE_GLIMMER_{CHECKPOINT,ASSISTANT} add source packing checks.
  ninfer_add_test(ninfer_muse_glimmer_1_5_30b_load_test
    SOURCES targets/muse_glimmer_1_5_30b/test_load.cpp
    LIBRARIES ninfer_engine)
  target_include_directories(ninfer_muse_glimmer_1_5_30b_load_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer/export
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer_1_5_30b/export)
  target_link_libraries(ninfer_muse_glimmer_1_5_30b_load_test PRIVATE CUDA::cudart
    ninfer_muse_glimmer_frontend)
  set_tests_properties(ninfer_muse_glimmer_1_5_30b_load_test PROPERTIES SKIP_RETURN_CODE 77)
  # Site table contract always; slot staging opt-in through NINFER_MUSE_GLIMMER_LORA_{WIDE,NARROW}.
  ninfer_add_test(ninfer_muse_glimmer_1_5_30b_lora_pool_test
    SOURCES targets/muse_glimmer_1_5_30b/test_lora_pool.cpp
    LIBRARIES ninfer_engine)
  target_include_directories(ninfer_muse_glimmer_1_5_30b_lora_pool_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer/export
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer_1_5_30b/export)
  target_link_libraries(ninfer_muse_glimmer_1_5_30b_lora_pool_test PRIVATE CUDA::cudart)
  set_tests_properties(ninfer_muse_glimmer_1_5_30b_lora_pool_test PROPERTIES SKIP_RETURN_CODE 77)
  ninfer_add_op_test(ninfer_muse_glimmer_1_5_30b_lora_leaves_test
    SOURCES targets/muse_glimmer_1_5_30b/test_lora_leaves.cpp
    LIBRARIES ninfer_engine)
  ninfer_internal_includes(ninfer_muse_glimmer_1_5_30b_lora_leaves_test)
  target_include_directories(ninfer_muse_glimmer_1_5_30b_lora_leaves_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer/export
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer_1_5_30b/export)
  target_link_libraries(ninfer_muse_glimmer_1_5_30b_lora_leaves_test PRIVATE CUDA::cudart)
  ninfer_add_test(ninfer_muse_glimmer_1_5_30b_vision_test
    SOURCES targets/muse_glimmer_1_5_30b/test_vision.cpp
    LIBRARIES ninfer_engine ninfer_muse_glimmer_frontend CUDA::cudart)
  target_include_directories(ninfer_muse_glimmer_1_5_30b_vision_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer/export
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer_1_5_30b/export)
  set_tests_properties(ninfer_muse_glimmer_1_5_30b_vision_test PROPERTIES SKIP_RETURN_CODE 77)
  # Real-artifact Engine route, opt-in through NINFER_MUSE_GLIMMER_WEIGHTS.
  ninfer_add_test(ninfer_muse_glimmer_1_5_30b_engine_real_test
    SOURCES targets/muse_glimmer_1_5_30b/test_engine_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_muse_glimmer_1_5_30b_engine_real_test PROPERTIES SKIP_RETURN_CODE 77)
  # Suspend/resume beside an in-process trainer (DFlash-2, dynamic Vision), opt-in through
  # NINFER_MUSE_GLIMMER_WEIGHTS and NINFER_MUSE_GLIMMER_LORA_POOL.
  ninfer_add_test(ninfer_muse_glimmer_1_5_30b_suspend_real_test
    SOURCES targets/muse_glimmer_1_5_30b/test_suspend_real.cpp targets/sticky_fault.cu
    LIBRARIES ninfer_engine CUDA::cudart)
  target_link_options(ninfer_muse_glimmer_1_5_30b_suspend_real_test PRIVATE
    LINKER:--wrap=cudaGraphLaunch,--wrap=cudaStreamEndCapture,--wrap=cudaGraphInstantiate)
  set_tests_properties(ninfer_muse_glimmer_1_5_30b_suspend_real_test PROPERTIES
    SKIP_RETURN_CODE 77)
  # Generative LoRA through the Program and the public Engine, opt-in through
  # NINFER_MUSE_GLIMMER_WEIGHTS, NINFER_MUSE_GLIMMER_LORA_POOL and NINFER_MUSE_GLIMMER_LORA_LINEAR.
  ninfer_add_test(ninfer_muse_glimmer_1_5_30b_engine_lora_real_test
    SOURCES targets/muse_glimmer_1_5_30b/test_engine_lora_real.cpp
    LIBRARIES ninfer_engine)
  ninfer_internal_includes(ninfer_muse_glimmer_1_5_30b_engine_lora_real_test)
  target_include_directories(ninfer_muse_glimmer_1_5_30b_engine_lora_real_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer/export
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer_1_5_30b/export)
  target_link_libraries(ninfer_muse_glimmer_1_5_30b_engine_lora_real_test PRIVATE CUDA::cudart)
  set_tests_properties(ninfer_muse_glimmer_1_5_30b_engine_lora_real_test PROPERTIES
    SKIP_RETURN_CODE 77)
  # Decisions through the public Engine: packed vs alone, long branches, question images, L1/L2
  # state reuse, adapter scoping, admission merging, and chat under DFlash-2 beside decisions.
  # Opt-in through NINFER_MUSE_GLIMMER_WEIGHTS and NINFER_MUSE_GLIMMER_LORA_DECISION_POOL.
  ninfer_add_test(ninfer_muse_glimmer_1_5_30b_decision_real_test
    SOURCES targets/muse_glimmer_1_5_30b/test_engine_decision_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_muse_glimmer_1_5_30b_decision_real_test PROPERTIES
    SKIP_RETURN_CODE 77)
  # Embeddings through the public Engine: packed vs alone, long items, Matryoshka widths, image
  # items, admission merging, chat (plain and DFlash-2) beside embeddings, and adapter kinds.
  # Opt-in through NINFER_MUSE_GLIMMER_WEIGHTS and NINFER_MUSE_GLIMMER_LORA_EMBEDDING_POOL.
  ninfer_add_test(ninfer_muse_glimmer_1_5_30b_embedding_real_test
    SOURCES targets/muse_glimmer_1_5_30b/test_engine_embedding_real.cpp
    LIBRARIES ninfer_engine)
  set_tests_properties(ninfer_muse_glimmer_1_5_30b_embedding_real_test PROPERTIES
    SKIP_RETURN_CODE 77)
  # Decision readouts for tools.parity.muse_glimmer_1_5_30b.decision (not a ctest).
  add_executable(ninfer_muse_glimmer_1_5_30b_decision_runner
    targets/muse_glimmer_1_5_30b/decision_runner.cpp)
  ninfer_internal_includes(ninfer_muse_glimmer_1_5_30b_decision_runner)
  target_include_directories(ninfer_muse_glimmer_1_5_30b_decision_runner PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer/export
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer_1_5_30b/export)
  target_link_libraries(ninfer_muse_glimmer_1_5_30b_decision_runner PRIVATE ninfer_engine
    ninfer_muse_glimmer_frontend CUDA::cudart)
  # Embedding head outputs and hidden vectors for tools.parity.muse_glimmer_1_5_30b.embedding
  # (not a ctest).
  add_executable(ninfer_muse_glimmer_1_5_30b_embedding_runner
    targets/muse_glimmer_1_5_30b/embedding_runner.cpp)
  ninfer_internal_includes(ninfer_muse_glimmer_1_5_30b_embedding_runner)
  target_include_directories(ninfer_muse_glimmer_1_5_30b_embedding_runner PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer/export
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer_1_5_30b/export)
  target_link_libraries(ninfer_muse_glimmer_1_5_30b_embedding_runner PRIVATE ninfer_engine
    ninfer_muse_glimmer_frontend CUDA::cudart)
  # Teacher-forced Program logits for tools/parity/muse_glimmer_1_5_30b/score.py.
  add_executable(ninfer_muse_glimmer_1_5_30b_program_runner
    targets/muse_glimmer_1_5_30b/program_runner.cpp)
  ninfer_internal_includes(ninfer_muse_glimmer_1_5_30b_program_runner)
  target_include_directories(ninfer_muse_glimmer_1_5_30b_program_runner PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer/export
    ${PROJECT_SOURCE_DIR}/src/targets/muse_glimmer_1_5_30b/export)
  target_link_libraries(ninfer_muse_glimmer_1_5_30b_program_runner PRIVATE ninfer_engine
    ninfer_muse_glimmer_frontend CUDA::cudart)
endif()
ninfer_add_test(ninfer_serve_options_test
  SOURCES test_serve_options.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_slot_files_test
  SOURCES test_slot_files.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_request_log_test
  SOURCES test_request_log.cpp
  LIBRARIES ninfer_serve)
ninfer_add_test(ninfer_systemone_product_test
  SOURCES test_systemone_product.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_product_systemone)
ninfer_add_test(ninfer_runtime_embedding_test
  SOURCES test_runtime_embedding.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_runtime_embedding)
ninfer_add_test(ninfer_openai_decisions_product_test
  SOURCES test_openai_decisions_product.cpp
  LIBRARIES ninfer_product_openai_decisions ninfer_product_systemone ninfer_runtime_decision)
ninfer_add_test(ninfer_openai_embeddings_product_test
  SOURCES test_openai_embeddings_product.cpp
  LIBRARIES ninfer_product_openai_embeddings)
if(NINFER_BUILD_QWEN3_8_27B)
  ninfer_add_test(ninfer_bench_support_test
  SOURCES test_ninfer_bench_support.cpp
          ${PROJECT_SOURCE_DIR}/bench/targets/qwen3_8_27b/ninfer_bench_support.cpp
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine)
target_include_directories(ninfer_bench_support_test PRIVATE ${PROJECT_SOURCE_DIR}/bench/targets/qwen3_8_27b)
endif()

# Shared Op numerical tests. Target-composed schedule tests are registered separately below.
set(ninfer_op_tests
  block_scaled_quant_router
  block_scaled_experts
  add_bias
  gelu
  silu_mul
  residual_add
  sigmoid_mul
  lora_delta_add
  rmsnorm
  gated_rmsnorm
  l2norm
  gated_delta_net
  causal_conv1d_silu
  ple_index
  ple_mix
  layer_norm
  embedding
  embedding_lora
  argmax
  gdn_gating
  gdn_gating_proj
  gdn_gating_proj_lora
  gdn_gating_proj_parent_lora
  rope
  spatial_grid
  spatial_linear
  vision_pos_embed
  vision_window
  vision_attention
  sampling
  token_logprobs
  scalar
  cast
  scatter
  pointer_head
  relative_attention
  relative_attention_segmented
  qsa_indexer
  position
  block_attention_residual
  gated_residual
  short_conv
  embedding_rmsnorm
  softcap
  block_dynamic_conv
  candidate_path
  loop_message_blend)
foreach(op IN LISTS ninfer_op_tests)
  ninfer_add_op_test(ninfer_${op}_test
    SOURCES ops/test_${op}.cpp
    LIBRARIES ninfer_ops)
endforeach()

add_test(NAME ninfer_block_scaled_checkpoint_test COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/ops/block_scaled_checkpoint.py $<TARGET_FILE:ninfer_block_scaled_experts_test>)
set_tests_properties(ninfer_block_scaled_checkpoint_test PROPERTIES SKIP_RETURN_CODE 77)

# Stateful, fused, and exact-shape Ops remain central even when the current implementation domain
# is one checkpoint/device.
ninfer_add_op_test(ninfer_gqa_attention_test
  SOURCES ops/test_gqa_attention.cpp
  LIBRARIES ninfer_ops Threads::Threads)
ninfer_add_op_test(ninfer_sparse_gqa_attention_test
  SOURCES ops/test_sparse_gqa_attention.cpp
  LIBRARIES ninfer_ops Threads::Threads)
ninfer_add_op_test(ninfer_bidirectional_gqa_attention_test
  SOURCES ops/test_bidirectional_gqa_attention.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_swa_test
  SOURCES ops/test_swa.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_kv_cache_append_prefix_test
  SOURCES ops/test_kv_cache_append_prefix.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_e8_root_codec_test
  SOURCES ops/test_e8_root_codec.cu
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gqa_attention_d128_test
  SOURCES ops/test_gqa_attention_d128.cpp
  LIBRARIES ninfer_ops Threads::Threads)
ninfer_add_op_test(ninfer_gqa_attention_d128_segmented_test
  SOURCES ops/test_gqa_attention_d128_segmented.cpp
  LIBRARIES ninfer_ops Threads::Threads)
ninfer_add_op_test(ninfer_prepare_masked_block_test
  SOURCES ops/test_prepare_masked_block.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_sparse_moe_test
  SOURCES ops/test_sparse_moe.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_mtp_pack_test
  SOURCES ops/test_mtp_pack.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_mtp_round_test
  SOURCES ops/test_mtp_round.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_speculative_round_test
  SOURCES ops/test_speculative_round.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_speculative_matched_test
  SOURCES ops/test_speculative_matched.cpp
  LIBRARIES ninfer_ops)
ninfer_add_linear_test(ninfer_linear_q4_a16_test ops/linear/test_q4_a16.cpp)
ninfer_add_linear_test(ninfer_linear_q5_a16_test ops/linear/test_q5_a16.cpp)
ninfer_add_linear_test(ninfer_linear_q6_a16_test ops/linear/test_q6_a16.cpp)
ninfer_add_linear_test(ninfer_linear_w8_a16_test ops/linear/test_w8_a16.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_head_lora_test
  ops/linear/test_head_lora.cpp
  ops/lora/projection_lora_test_common.cpp)
ninfer_add_linear_test(ninfer_linear_nvfp4_a16_test ops/linear/test_nvfp4_a16.cpp)
ninfer_add_linear_test(ninfer_linear_nvfp4_a4_test ops/linear/test_nvfp4_a4.cpp)
ninfer_add_op_test(ninfer_linear_bf16_a16_test
  SOURCES ops/linear/test_bf16_a16.cpp
  LIBRARIES ninfer_ops)
ninfer_add_fused_linear_test(
  ninfer_attn_input_proj_test
  ops/test_attn_input_proj.cpp
  ops/lora/projection_lora_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_attn_input_proj_lora_test
  ops/test_attn_input_proj_lora.cpp
  ops/lora/projection_lora_test_common.cpp)
ninfer_add_op_test(ninfer_direct_projection_test
  SOURCES ops/linear/test_direct_projection.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_block_draft_test SOURCES ops/test_block_draft.cpp LIBRARIES ninfer_ops)
ninfer_add_fused_linear_test(
  ninfer_gdn_input_proj_test
  ops/test_gdn_input_proj.cpp
  ops/lora/projection_lora_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_gdn_input_proj_lora_test
  ops/test_gdn_input_proj_lora.cpp
  ops/lora/projection_lora_test_common.cpp)
ninfer_add_op_test(ninfer_gdn_input_proj_conv_snapshot_test
  SOURCES ops/test_gdn_input_proj_conv_snapshot.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gdn_input_proj_conv_record_test
  SOURCES ops/test_gdn_input_proj_conv_record.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_gated_delta_net_replay_record_test
  SOURCES ops/test_gated_delta_net_replay_record.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_token_int8_test
  SOURCES ops/affine_linear/test_token.cpp
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_affine_linear_test
  SOURCES ops/affine_linear/test_linear.cpp
  LIBRARIES ninfer_ops)
add_test(NAME ninfer_affine_checkpoint_test COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/ops/affine_linear/checkpoint.py $<TARGET_FILE:ninfer_affine_linear_test>)
set_tests_properties(ninfer_affine_checkpoint_test PROPERTIES SKIP_RETURN_CODE 77
  ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}")
ninfer_add_op_test(ninfer_gdn_replay_fold_test
  SOURCES ops/test_gdn_replay_fold.cpp
  LIBRARIES ninfer_ops)
ninfer_add_fused_linear_test(
  ninfer_linear_add_q5_a16_test
  ops/linear_add/test_q5_a16.cpp
  ops/linear_add/linear_add_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_add_q5_a8_test
  ops/linear_add/test_q5_a8.cpp
  ops/linear_add/linear_add_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_add_q5_lora_test
  ops/linear_add/test_q5_lora.cpp
  ops/lora/projection_lora_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_add_bf16_a16_test
  ops/linear_add/test_bf16_a16.cpp
  ops/linear_add/linear_add_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_add_w8_a16_test
  ops/linear_add/test_w8_a16.cpp
  ops/linear_add/linear_add_test_common.cpp)
ninfer_add_op_test(ninfer_linear_add_nvfp4_test
  SOURCES ops/linear_add/test_nvfp4.cpp
  LIBRARIES ninfer_ops)
ninfer_add_fused_linear_test(
  ninfer_linear_pair_w8_a16_test
  ops/linear_pair/test_w8_a16.cpp
  ops/linear_pair/linear_pair_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_swiglu_q4_a16_test
  ops/linear_swiglu/test_q4_a16.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)

ninfer_add_fused_linear_test(
  ninfer_linear_swiglu_q4_a8_test
  ops/linear_swiglu/test_q4_a8.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_swiglu_q4_lora_test
  ops/linear_swiglu/test_q4_lora.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_swiglu_w8_a16_test
  ops/linear_swiglu/test_w8_a16.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)
ninfer_add_fused_linear_test(
  ninfer_linear_swiglu_nvfp4_test
  ops/linear_swiglu/test_nvfp4.cpp
  ops/linear_swiglu/linear_swiglu_test_common.cpp)

if(NINFER_BUILD_QWEN3_8_27B)
  ninfer_add_test(ninfer_qwen3_8_27b_visual_scatter_test
  SOURCES targets/qwen3_8_27b/test_visual_scatter.cpp
  LIBRARIES ninfer_engine ninfer_core)
  set_tests_properties(ninfer_qwen3_8_27b_visual_scatter_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Isolated E8 Lattice Tensor Core KV Codec Testbed
add_executable(ninfer_test_e8_codec
  ${PROJECT_SOURCE_DIR}/tools/test_kv/verify_1m_retrieval.cu
  ${PROJECT_SOURCE_DIR}/tools/test_kv/test_e8_codec.cu)
target_include_directories(ninfer_test_e8_codec PRIVATE
  ${PROJECT_SOURCE_DIR}/tools/test_kv
  ${PROJECT_SOURCE_DIR}/src/ops/kernel
  ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ninfer_test_e8_codec PRIVATE CUDA::cudart)
set_target_properties(ninfer_test_e8_codec PROPERTIES CUDA_ARCHITECTURES "89")
# The testbed carries its own reference implementation of the E8 mathematics and does not
# include src/ops/kernel/e8_root_codec.cuh, so this is an algorithm oracle, not coverage of
# the shipped codec. ninfer_e8_root_codec_test below drives the production header.
add_test(NAME ninfer_test_e8_codec COMMAND ninfer_test_e8_codec)
set_tests_properties(ninfer_test_e8_codec PROPERTIES SKIP_RETURN_CODE 77)

# These tests deliberately compile against the exact target's internal contracts; the target does
# not export impl/ to ordinary consumers.
if(NINFER_BUILD_QWEN3_8_27B)
  target_include_directories(ninfer_qwen3_8_27b_visual_scatter_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_27b/impl
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_27b/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8/export)
endif()
if(NINFER_BUILD_QWEN3_8_27B OR NINFER_BUILD_INKLING2_MINI OR NINFER_BUILD_QWEN4_35B_A3B)
  add_executable(ninfer_vision_lease_real test_vision_lease_real.cpp)
  target_compile_definitions(ninfer_vision_lease_real PRIVATE
    VISION_TEST_QWEN=$<BOOL:${NINFER_BUILD_QWEN3_8_27B}>
    VISION_TEST_QWEN4=$<BOOL:${NINFER_BUILD_QWEN4_35B_A3B}>
    VISION_TEST_INKLING=$<BOOL:${NINFER_BUILD_INKLING2_MINI}>)
  target_include_directories(ninfer_vision_lease_real PRIVATE ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen3_8_27b/export ${PROJECT_SOURCE_DIR}/src/targets/inkling2/export
    ${PROJECT_SOURCE_DIR}/src/targets/inkling2_mini/export ${PROJECT_SOURCE_DIR}/src/targets/qwen4/export
    ${PROJECT_SOURCE_DIR}/src/targets/qwen4_35b_a3b/export)
  target_link_libraries(ninfer_vision_lease_real PRIVATE ninfer_engine ninfer_core)
  set(vision_families)
  if(NINFER_BUILD_QWEN3_8_27B)
    list(APPEND vision_families qwen)
  endif()
  if(NINFER_BUILD_INKLING2_MINI)
    list(APPEND vision_families inkling)
  endif()
  if(NINFER_BUILD_QWEN4_35B_A3B)
    list(APPEND vision_families qwen4)
  endif()
  foreach(family IN LISTS vision_families)
    add_test(NAME ninfer_${family}_vision_lease_embeddings COMMAND ninfer_vision_lease_real ${family})
    set_tests_properties(ninfer_${family}_vision_lease_embeddings PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
endif()
