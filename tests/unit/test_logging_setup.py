from music_decoder.logging_setup import get_logger


def test_get_logger_returns_named_logger():
    log = get_logger("test_mod")
    assert log.name == "music_decoder.test_mod"
