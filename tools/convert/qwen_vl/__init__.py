"""Converter pieces shared by the Qwen3.8 and Qwen4 families.

They cover the identical Vision tower, the head-interleaved query/gate split of
Qwen gated attention, and the optimized proposal head over the shared Qwen
token vocabulary. Each family still owns its frontend resources and its exact
target inventories.
"""
