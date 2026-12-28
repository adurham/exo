"""NemoChonk (Mistral 5 Nano / Flash): the model is in this folder's model.py — exo's
mlx-lm has no ``nemochonk`` (ml-explore/mlx-lm#2203, still open).  No tensor-parallel
strategy (63 GB fits one Studio); a pipeline split over several nodes runs through exo's
generic pipeline path, with ``sharding.fix_pipeline_shard`` re-finding the shard's mask
anchors (fa_idx / ssm_idx) after the layer list is cut.

Output parsing: Mistral 5 writes tool calls as ``[TOOL_CALLS]name[ARGS]{...}`` with no end
marker (see parser.py).  Its own OutputParser reads them, in place of exo's generic
start/end-marker tool-call parser; it runs only for prompts that offer tools
(``[AVAILABLE_TOOLS]``) and after the thinking-tag parser (``[THINK]...[/THINK]``)."""

from exo.worker.engines.mlx.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
    OutputParser,
)
from exo.worker.engines.mlx.models.nemochonk.config import (
    ModelArgs as NemoChonkModelArgs,
)
from exo.worker.engines.mlx.models.nemochonk.model import Model as NemoChonkModel
from exo.worker.engines.mlx.models.nemochonk.parser import (
    offers_tools,
    parse_mistral5,
)
from exo.worker.engines.mlx.models.nemochonk.reasoning import HOOK as REASONING_EFFORT_HOOK
from exo.worker.engines.mlx.models.nemochonk.sharding import fix_pipeline_shard
from exo.worker.engines.mlx.models.nemochonk.spec import SPEC
from exo.worker.engines.mlx.models.nemochonk.tokenizer import LOADER

FAMILY = ModelFamily(
    spec=SPEC,
    architectures=(
        Architecture(
            model_type="nemochonk",
            model_class=NemoChonkModel,
            fix_pipeline_shard=fix_pipeline_shard,
            output_parser=OutputParser(
                parse=parse_mistral5,
                after_thinking_parser=True,
                applies_to_prompt=offers_tools,
                # Small models write numbers as strings now and then ("a": "17").
                coerces_to_tool_schemas=True,
            ),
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
