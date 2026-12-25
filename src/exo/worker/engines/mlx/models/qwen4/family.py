from mlx_lm.models.qwen4_moe import Model as Qwen4MoeModel

from exo.worker.engines.mlx.models.family import Architecture, ModelFamily
from exo.worker.engines.mlx.models.qwen4.pipeline import pipeline_parallel
from exo.worker.engines.mlx.models.qwen4.sharding import Qwen4MoeShardingStrategy
from exo.worker.engines.mlx.models.qwen4.spec import SPEC
from exo.worker.engines.mlx.models.qwen4.tokenizer import LOADER

FAMILY = ModelFamily(
    spec=SPEC,
    architectures=(
        Architecture(
            model_type="qwen4_moe",
            model_class=Qwen4MoeModel,
            tensor_parallel=Qwen4MoeShardingStrategy,
            pipeline_parallel=pipeline_parallel,
        ),
    ),
    tokenizer_loader=LOADER,
)
