"""NemoChonk (Mistral 5 Nano / Flash): the model is in this folder's model.py — exo's
mlx-lm has no ``nemochonk`` (ml-explore/mlx-lm#2203, still open).  Single node only for
now: no tensor-parallel strategy (63 GB fits one Studio)."""

from exo.worker.engines.mlx.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
)
from exo.worker.engines.mlx.models.nemochonk.config import (
    ModelArgs as NemoChonkModelArgs,
)
from exo.worker.engines.mlx.models.nemochonk.model import Model as NemoChonkModel
from exo.worker.engines.mlx.models.nemochonk.reasoning import HOOK as REASONING_EFFORT_HOOK
from exo.worker.engines.mlx.models.nemochonk.spec import SPEC
from exo.worker.engines.mlx.models.nemochonk.tokenizer import LOADER

FAMILY = ModelFamily(
    spec=SPEC,
    architectures=(
        Architecture(
            model_type="nemochonk",
            model_class=NemoChonkModel,
        ),
    ),
    model_classes=(
        ModelClasses(
            model_type="nemochonk",
            model_class=NemoChonkModel,
            model_args_class=NemoChonkModelArgs,
        ),
    ),
    reasoning_effort_hook=REASONING_EFFORT_HOOK,
    tokenizer_loader=LOADER,
)
