from chzzk_script_maker.transcriber import (
    MAX_PROMPT_TOKENS,
    ChannelContext,
    WhisperEngine,
    is_hallucination,
    is_prompt_echo,
    resolve_device_and_compute_type,
)


def test_hallucination_and_prompt_echo_filters():
    assert is_hallucination("Thank you for watching!") is True
    assert is_hallucination("MBC") is True
    assert is_hallucination("시청해주셔서 감사합니다") is True
    assert is_hallucination("오늘 방송 진짜 재밌네요") is False

    base_prompt = "김스트리머, 마인크래프트, 오늘의 방송 제목, 네더라이트"
    assert is_prompt_echo("김스트리머 마인크래프트", base_prompt, 0.45) is True
    assert is_prompt_echo("마인크래프트", base_prompt, 0.10) is False
    assert is_prompt_echo("여기 다이아 발견했어요", base_prompt, 0.45) is False


def test_prompt_token_cache_skips_redundant_encoding():
    ctx = ChannelContext(
        channel_id="ch1",
        streamer_name="테스터",
        broadcast_title="캐시 테스트",
    )
    calls = 0
    engine = object.__new__(WhisperEngine)

    def count_tokens(text):
        nonlocal calls
        calls += 1
        return len(text.split()) * 4 if text else 0

    engine.count_tokens = count_tokens
    engine.add_final_sentence_to_context(ctx, "첫 번째 문장")
    first_calls = calls
    assert first_calls >= 1

    cached1 = engine.trim_context_to_budget(ctx, MAX_PROMPT_TOKENS)
    cached2 = engine.trim_context_to_budget(ctx, MAX_PROMPT_TOKENS)
    assert cached1 == cached2
    assert calls == first_calls

    ctx.update_metadata(custom_prompt="신규힌트", tags=["발로란트", "승급전"])
    updated = engine.trim_context_to_budget(ctx, MAX_PROMPT_TOKENS)
    assert updated is not None and "신규힌트" in updated
    assert "발로란트" in updated
    assert calls > first_calls


def test_resolve_device_and_compute_type():
    dev, ct = resolve_device_and_compute_type("cpu", "auto")
    assert dev == "cpu"
    assert ct == "int8"
    dev2, ct2 = resolve_device_and_compute_type("cuda", "auto")
    assert dev2 == "cuda"
    assert ct2 == "int8_float16"
