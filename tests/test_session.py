"""Session rotation and continuity-hint tests."""

from yrobot.session import ConversationMemory, RotationPolicy


def test_rotation_waits_for_quiet_boundary():
    policy = RotationPolicy(time_budget_s=280, kv_budget=7200)
    assert not policy.should_rotate(elapsed_s=281, kv_tokens=100, quiet=False)
    assert policy.should_rotate(elapsed_s=281, kv_tokens=100, quiet=True)
    assert not policy.should_rotate(elapsed_s=295.9, kv_tokens=100, quiet=False)
    assert policy.should_rotate(elapsed_s=296.0, kv_tokens=100, quiet=False)


def test_rotation_uses_kv_budget():
    policy = RotationPolicy(time_budget_s=280, kv_budget=7200)
    assert not policy.should_rotate(elapsed_s=100, kv_tokens=7201, quiet=False)
    assert policy.should_rotate(elapsed_s=100, kv_tokens=7201, quiet=True)


def test_kv_budget_gets_the_same_bounded_grace_as_time_budget():
    policy = RotationPolicy(time_budget_s=280, kv_budget=7200, grace_s=30)
    assert not policy.should_rotate(elapsed_s=100, kv_tokens=7201, quiet=False)
    assert not policy.should_rotate(elapsed_s=129, kv_tokens=8000, quiet=False)
    assert policy.should_rotate(elapsed_s=130, kv_tokens=8000, quiet=False)


def test_rotation_policy_resets_between_sessions():
    policy = RotationPolicy(time_budget_s=1, kv_budget=7200, grace_s=30)
    assert not policy.should_rotate(elapsed_s=2, kv_tokens=0, quiet=False)
    policy.reset()
    assert not policy.should_rotate(elapsed_s=2, kv_tokens=0, quiet=False)


def test_conversation_memory_is_bounded_and_transport_transparent():
    memory = ConversationMemory(max_chars=24)
    memory.append_assistant("第一段回答。")
    memory.append_assistant("第二段比较长的回答。")
    prompt = memory.prompt("base")
    assert prompt.startswith("base\n")
    assert "Continue naturally" in prompt
    assert "第二段" in prompt
    assert len(prompt.rsplit(": ", 1)[-1]) <= 24


def test_empty_memory_does_not_change_prompt():
    assert ConversationMemory().prompt("base") == "base"


def test_conversation_memory_preserves_streaming_tokens_and_separates_turns():
    memory = ConversationMemory()
    memory.append_assistant("Hel")
    memory.append_assistant("lo ")
    memory.append_assistant("world!")
    memory.mark_turn_end()

    memory.append_assistant("   \n ")
    memory.mark_turn_end()

    memory.append_assistant("你好")
    memory.append_assistant("，Reachy")

    prompt = memory.prompt("base")
    assert prompt.endswith("Your recent spoken output was: Hello world! 你好，Reachy")


def test_conversation_memory_evicts_oldest_turns_over_max_chars():
    memory = ConversationMemory(max_chars=20)
    memory.append_assistant("first turn text")
    memory.mark_turn_end()
    memory.append_assistant("second turn text")
    memory.mark_turn_end()

    prompt = memory.prompt("base")
    tail = prompt.rsplit(": ", 1)[-1]
    assert len(tail) <= 20
    assert "first" not in tail
    assert "second turn text" in tail


def test_conversation_memory_carries_physical_context_on_rollover():
    memory = ConversationMemory()
    memory.append_assistant("我在看这个杯子。")
    memory.mark_turn_end()
    memory.update_context(face_present=True, gaze_deg=18.0, last_event="face_enter")

    prompt = memory.prompt("base")
    assert "user_face=present, head_yaw_deg=18, recent_event=face_enter." in prompt
    assert "Your recent spoken output was: 我在看这个杯子。" in prompt
