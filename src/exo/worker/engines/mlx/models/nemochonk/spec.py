from exo.worker.engines.mlx.models.spec import EosRule, FamilySpec

SPEC = FamilySpec(
    name="nemochonk",
    model_types=frozenset({"nemochonk"}),
    eos_rules=(
        # Mistral 5's Tekken tokenizer: 2 is </s>.  (The tokenizer's own config already
        # lists it; this covers checkpoints whose tokenizer_config.json doesn't.)
        EosRule(("nemochonk", "mistral-5-nano", "mistral-5-flash", "mistral5"), (2,)),
    ),
)
