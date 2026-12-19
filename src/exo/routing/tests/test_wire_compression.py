"""Large topic payloads are zstd-compressed on the wire (router.wire_pack / wire_unpack); small ones and old-format messages are untouched."""

import asyncio
import os

import pytest

from exo.routing import router as router_module
from exo.routing.router import TopicRouter, wire_pack, wire_unpack
from exo.routing.topics import LOCAL_EVENTS
from exo.shared.models.model_cards import ModelId
from exo.shared.types.chunks import ErrorChunk
from exo.shared.types.common import CommandId, NodeId, SessionId, SystemId
from exo.shared.types.events import ChunkGenerated, LocalForwarderEvent
from exo.utils.channels import Receiver, channel


def event_with_message(message: str) -> LocalForwarderEvent:
    return LocalForwarderEvent(
        origin=SystemId(),
        origin_idx=0,
        session=SessionId(master_node_id=NodeId("master"), election_clock=0),
        event=ChunkGenerated(
            command_id=CommandId(),
            chunk=ErrorChunk(model=ModelId("test-model"), error_message=message),
        ),
    )


def router() -> tuple[TopicRouter[LocalForwarderEvent], Receiver[LocalForwarderEvent], Receiver[tuple[str, bytes]]]:
    networking_sender, networking_receiver = channel[tuple[str, bytes]]()
    topic_router = TopicRouter[LocalForwarderEvent](LOCAL_EVENTS, networking_sender)
    subscriber, received = channel[LocalForwarderEvent]()
    topic_router.senders.add(subscriber)
    return topic_router, received, networking_receiver


def conversation(chars: int) -> str:
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
    return " ".join(words[(i * 7 + i // 5) % len(words)] + str(i % 97) for i in range(chars // 7))


def test_a_small_message_is_sent_as_it_is() -> None:
    data = LOCAL_EVENTS.serialize(event_with_message("short"))
    assert wire_pack(data) is data


def test_a_large_message_shrinks_and_round_trips() -> None:
    data = LOCAL_EVENTS.serialize(event_with_message(conversation(1_200_000)))
    assert len(data) > router_module._COMPRESS_MIN_BYTES
    packed = wire_pack(data)
    assert packed.startswith(b"\x00ZS1") and len(packed) < len(data) // 3
    assert wire_unpack(packed) == data


def test_a_duplicated_conversation_costs_almost_nothing_extra() -> None:
    text = conversation(900_000)
    once = len(wire_pack(LOCAL_EVENTS.serialize(event_with_message(text))))
    twice = len(wire_pack(LOCAL_EVENTS.serialize(event_with_message(text + text))))
    assert twice < once * 1.3


def test_the_router_round_trip_delivers_the_original_item() -> None:
    async def scenario() -> None:
        sent = event_with_message(conversation(800_000))
        sender_router, _, wire = router()
        await sender_router._send_out(sent)
        topic, data = wire.collect()[0]
        assert topic == str(LOCAL_EVENTS.topic) and data.startswith(b"\x00ZS1")

        receiver_router, received, _ = router()
        await receiver_router.publish_bytes(data)
        assert received.collect() == [sent]

    asyncio.run(scenario())


def test_an_old_format_message_is_still_read() -> None:
    async def scenario() -> None:
        sent = event_with_message(conversation(800_000))
        receiver_router, received, _ = router()
        await receiver_router.publish_bytes(LOCAL_EVENTS.serialize(sent))     # uncompressed, as an older node sends it
        assert received.collect() == [sent]

    asyncio.run(scenario())


def test_a_corrupt_compressed_message_is_dropped() -> None:
    async def scenario() -> None:
        receiver_router, received, _ = router()
        await receiver_router.publish_bytes(b"\x00ZS1" + os.urandom(2000))
        assert received.collect() == []

    asyncio.run(scenario())


def test_the_threshold_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(router_module, "_COMPRESS_MIN_BYTES", 0)
    data = LOCAL_EVENTS.serialize(event_with_message(conversation(1_200_000)))
    assert wire_pack(data) is data
