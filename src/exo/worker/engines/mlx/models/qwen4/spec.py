from exo.worker.engines.mlx.models.spec import EosRule, FamilySpec, PlacementRules

SPEC = FamilySpec(
    name="qwen4",
    model_types=frozenset({"qwen4_moe"}),
    tensor_parallel_architectures=frozenset({"Qwen4MoeForConditionalGeneration"}),
    placement=PlacementRules(pipeline_even_layers=True),
    eos_rules=(
        # 248046 (<|im_end|>), 248044 (<|endoftext|>)
        EosRule(("qwen4", "qwen-4"), (248046, 248044)),
    ),
)
