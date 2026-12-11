"""Inkling 2 Mini adapter bindings. Layer numbers index stored weights, not visits."""

from dataclasses import dataclass

from tools.artifact.container import ArtifactIdentity, TensorSpec

IDENTITY = ArtifactIdentity("inkling-2-mini", "lora-bf16")
LAYERS = 24
SUPPORTED_RANKS = (8, 16, 32, 64)
HIDDEN = 2304
# The token whose final-norm hidden state an embedding head reads (EOS 200006).
EMBEDDING_POOLING_TOKEN = "<|content_model_end_sampling|>"
EMBEDDING_READOUT = "final_norm"
EXPERTS = 128


def bf16(name: str, shape: tuple[int, ...]) -> TensorSpec:
    return TensorSpec(name, shape, "BF16", "contiguous-le-v1")


@dataclass(frozen=True)
class Site:
    module: str
    columns: int
    rows: int
    experts: int = 0

    def factors(self, layer: int, rank: int) -> tuple[TensorSpec, TensorSpec]:
        prefix = f"text/layers/{layer}/{self.module.replace('.', '/')}"
        planes = (self.experts,) if self.experts else ()
        return (
            bf16(prefix + "/lora_a", (*planes, rank, self.columns)),
            bf16(prefix + "/lora_b", (*planes, self.rows, rank)),
        )


SITES = (
    Site("attn.wq_du", HIDDEN, 3072),
    Site("attn.wr_du", HIDDEN, 384),
    Site("attn.gate_attn", HIDDEN, 3072),
    Site("attn.attn_sink_proj", HIDDEN, 24),
    Site("attn.wk_dv", HIDDEN, 1024),
    Site("attn.wv_dv", HIDDEN, 1024),
    Site("attn.wo_ud", 3072, HIDDEN),
    Site("mlp.experts.w13_weight", HIDDEN, 2304, EXPERTS),
    Site("mlp.experts.w2_weight", 1152, HIDDEN, EXPERTS),
)

POINTER_DIM = 256
HEAD_TENSORS = {
    f"{projection}.{member}": bf16(f"decision/head/{projection}/{member}", shape)
    for projection in ("query", "key")
    for member, shape in (("weight", (POINTER_DIM, HIDDEN)), ("bias", (POINTER_DIM,)))
}
METADATA_OBJECT = "decision/metadata"
DELIMITER_IDS = dict(
    zip(
        ("state", "question", "option_open", "option_close", "decide"),
        range(200011, 200016),
        strict=True,
    )
)
DELIMITERS = {key: f"<|unused_{token}|>" for key, token in DELIMITER_IDS.items()}
