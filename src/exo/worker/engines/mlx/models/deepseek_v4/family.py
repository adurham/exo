import os

from mlx_lm.models.deepseek_v4 import Model as MlxLmDeepseekV4Model

from exo.worker.engines.mlx import (
    jaccl_collectives,  # noqa: F401  (undoes what importing mlx-lm's model does to the others)
)
from exo.worker.engines.mlx.models.deepseek_v4 import prompt
from exo.worker.engines.mlx.models.deepseek_v4.mlx_lm_sharding import (
    MlxLmDeepseekV4ShardingStrategy,
)
from exo.worker.engines.mlx.models.deepseek_v4.model import Model as DeepseekV4Model
from exo.worker.engines.mlx.models.deepseek_v4.model import (
    ModelArgs as DeepseekV4ModelArgs,
)
from exo.worker.engines.mlx.models.deepseek_v4.parser import (
    parse_deepseek_v4,
    parse_deepseek_v4_with_tokenizer,
)
from exo.worker.engines.mlx.models.deepseek_v4.sharding import (
    DeepseekV4ShardingStrategy,
)
from exo.worker.engines.mlx.models.deepseek_v4.spec import SPEC
from exo.worker.engines.mlx.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
    OutputParser,
    PromptEncoder,
)

# adurham fork: DeepSeek V4 loads as mlx-lm's model (adurham/mlx-lm), which this fork's
# speculative decoding (MTP, DSpark), sequence-split attention and pipeline code are built
# on. EXO_DSV4_UPSTREAM_MODEL=1 loads upstream exo's own model (model.py) instead, without
# any of those.
_USE_UPSTREAM_MODEL = os.environ.get("EXO_DSV4_UPSTREAM_MODEL", "0") == "1"


def _is_deepseek_v4(normalized_model_id: str) -> bool:
    return "deepseek-v4" in normalized_model_id


_OUTPUT_PARSER = OutputParser(
    parse=parse_deepseek_v4,
    parse_with_tokenizer=parse_deepseek_v4_with_tokenizer,
    after_thinking_parser=True,
    applies_to_model_id=_is_deepseek_v4,
)


FAMILY = ModelFamily(
    spec=SPEC,
    architectures=(
        Architecture(
            model_type="deepseek_v4",
            model_class=DeepseekV4Model,
            tensor_parallel=DeepseekV4ShardingStrategy,
            pipeline_layer_count="num_layers",
            output_parser=_OUTPUT_PARSER,
        ),
        Architecture(
            model_type="deepseek_v4",
            model_class=MlxLmDeepseekV4Model,
            tensor_parallel=MlxLmDeepseekV4ShardingStrategy,
            pipeline_layer_count="num_layers",
            output_parser=_OUTPUT_PARSER,
        ),
    ),
    model_classes=(
        ModelClasses(
            model_type="deepseek_v4",
            model_class=DeepseekV4Model,
            model_args_class=DeepseekV4ModelArgs,
        ),
    )
    if _USE_UPSTREAM_MODEL
    else (),
    prompt_encoder=PromptEncoder(
        applies_to=prompt.applies_to,
        encode=prompt.encode_prompt,
        model_types=frozenset({"deepseek_v4"}),
        # Chat mode and earlier turns end the assistant prefix with a bare `</think>`.
        exact_think_tags=True,
    ),
)
