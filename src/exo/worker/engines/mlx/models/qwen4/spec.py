from exo.worker.engines.mlx.models.spec import EosRule, FamilySpec

SPEC = FamilySpec(
    name="qwen4",
    model_types=frozenset({"qwen4_moe"}),
    tensor_parallel_architectures=frozenset({"Qwen4MoeForConditionalGeneration"}),
    eos_rules=(
        # 248046 (<|im_end|>), 248044 (<|endoftext|>)
        EosRule(("qwen4", "qwen-4"), (248046, 248044)),
    ),
)
