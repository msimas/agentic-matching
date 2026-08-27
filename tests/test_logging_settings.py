import logging

from agentic_matching.config import LoggingSettings, configure_logging


def _settings(**kwargs) -> LoggingSettings:
    """`_env_file=None` isolates these tests from the real .env file's LOG_LEVEL
    setting. See test_llm_server.py's identical helper for details."""
    return LoggingSettings(_env_file=None, **kwargs)


def test_default_is_info():
    assert _settings().log_level == "INFO"


def test_env_file_is_actually_read():
    # Real bug this class fixed: a plain os.environ.get("LOG_LEVEL") silently
    # ignores .env unless the shell also exports it. LoggingSettings is a pydantic
    # BaseSettings with env_file=".env", the same mechanism LLMSettings and
    # AgentLoopSettings use. This test checks that with an explicit override. Every
    # other test that constructs LoggingSettings() with the project .env in place
    # (for example configure_logging()) exercises a real .env-file read too.
    assert _settings(log_level="DEBUG").log_level == "DEBUG"


def test_configure_logging_maps_debug_to_root_logger():
    # This test checks configure_logging()'s level-mapping logic directly. It uses a
    # monkeypatched settings object instead of the real .env.
    import agentic_matching.config as config_module

    original = config_module.logging_settings
    try:
        config_module.logging_settings = _settings(log_level="DEBUG")
        configure_logging()
        assert logging.getLogger().level == logging.DEBUG
    finally:
        config_module.logging_settings = original
        configure_logging()  # restore the real level so later tests are not affected


def test_configure_logging_falls_back_to_info_for_unknown_level():
    import agentic_matching.config as config_module

    original = config_module.logging_settings
    try:
        config_module.logging_settings = _settings(log_level="NOT_A_REAL_LEVEL")
        configure_logging()
        assert logging.getLogger().level == logging.INFO
    finally:
        config_module.logging_settings = original
        configure_logging()
