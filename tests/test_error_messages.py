from rag.qa import friendly_error_message


def test_friendly_error_message_for_auth_error():
    msg = friendly_error_message(_make("AuthenticationError", "Error code: 401 - Incorrect API key provided"))
    assert "api key" in msg.lower()
    assert "platform.openai.com" in msg


def test_friendly_error_message_for_quota_error():
    msg = friendly_error_message(_make("RateLimitError", "insufficient_quota"))
    assert "billing" in msg.lower()


def test_friendly_error_message_for_connection_error():
    msg = friendly_error_message(_make("APIConnectionError", "connection failed"))
    assert "internet connection" in msg.lower()


def test_friendly_error_message_falls_back_for_unknown_errors():
    msg = friendly_error_message(_make("SomeOtherError", "something odd"))
    assert "something odd" in msg


def _make(class_name: str, message: str) -> Exception:
    """Build an exception instance of a given class name, so we can test
    friendly_error_message()'s type-name matching without importing the
    real (optional-dependency) openai exception classes."""
    error_cls = type(class_name, (Exception,), {})
    return error_cls(message)
