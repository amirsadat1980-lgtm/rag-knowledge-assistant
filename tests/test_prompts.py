from rag.prompts import NOT_FOUND_PHRASE, SYSTEM_PROMPT, build_user_prompt, format_context


def test_format_context_numbers_each_chunk():
    result = format_context(["first chunk", "second chunk"])
    assert "[1] first chunk" in result
    assert "[2] second chunk" in result


def test_format_context_handles_no_chunks():
    assert "no context" in format_context([]).lower()


def test_build_user_prompt_includes_question_and_context():
    prompt = build_user_prompt("What is the refund policy?", ["Refunds are given within 30 days."])
    assert "What is the refund policy?" in prompt
    assert "Refunds are given within 30 days." in prompt


def test_system_prompt_requires_the_not_found_phrase_verbatim():
    assert NOT_FOUND_PHRASE in SYSTEM_PROMPT
