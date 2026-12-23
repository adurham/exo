from exo.shared.models.model_cards import ModelCard
from exo.shared.types.worker.instances import InstanceMeta
from exo.shared.types.worker.shards import Sharding
from exo.utils.pydantic_ext import FrozenModel


class PlacementRequest(FrozenModel):
    """What to place: a model, how to shard it, the kind of instance, and the fewest nodes."""

    model_card: ModelCard
    sharding: Sharding
    instance_meta: InstanceMeta
    min_nodes: int
    # True for a placement the JIT request path makes by itself (a chat request arrived for a
    # model with no instance): it must also leave each node the JIT growth reserve free
    # (exo.master.placement_utils.jit_memory_reserve), and its instance is tagged ``jit``, so
    # that the idle reaper may unload it. A user's launch leaves it False: no reserve check,
    # never reaped.
    jit: bool = False
