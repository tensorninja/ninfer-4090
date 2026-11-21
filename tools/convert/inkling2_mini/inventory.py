"""Closed native binding table, independent of the input shard headers."""

import json
from dataclasses import dataclass
from pathlib import Path

from tools.artifact.container import ArtifactIdentity, TensorSpec

IDENTITY = ArtifactIdentity("inkling-2-mini", "native")
REVISION = "ed40e7da625f594fc9c4990f5f66be24873c22d7"
RESOURCES = {
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "tokenizer_config.json": "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636",
    "special_tokens_map.json": "c16f44b3594563d82743ddb0417a2be1bfe3e2000dfad2da4b8f32554593e1a0",
    "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    "generation_config.json": "a08737c07a65a8fdf69f7cf086576210e5aad4b241437090b26d7b0c4f7905f7",
    "processor_config.json": "d7350adce18c8be4b607f261c8f0f7eabbf720bb7aaf648a43d4f8372bbacc2d",
    "tiktoken/tokenizer.model": "f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8",
}
CONFIGS = {
    "config.json": "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
    "hf_quant_config.json": "7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143",
}
REGION_PREFIX = {"text": "model.llm.", "vision": "model.visual.", "dspark": ""}


@dataclass(frozen=True)
class Binding:
    spec: TensorSpec
    source: str
    source_dtype: str
    source_shape: tuple[int, ...]
    region: str


def bindings() -> list[Binding]:
    table = json.loads(Path(__file__).with_name("bindings.json").read_text())
    result = []
    for group in table:
        for pattern, (fmt, dtype, dims) in group["tensors"].items():
            for i in group["indices"]:
                name = pattern.replace("#", str(i))
                region, suffix = name.split("/", 1)
                source = REGION_PREFIX[region] + suffix.replace("/", ".")
                shape = tuple(dims)
                source_shape = (*shape[:-1], shape[-1] // 2) if fmt == "E2M1" else shape
                layout = (
                    "contiguous-le-v1"
                    if fmt in ("BF16", "FP32")
                    else "expert-plane-row-major-v1"
                )
                result.append(
                    Binding(
                        TensorSpec(name, shape, fmt, layout),
                        source,
                        dtype,
                        source_shape,
                        region,
                    )
                )
    return result
