"""Configuration must fail loudly at startup rather than quietly mid-call."""

from pathlib import Path

import pytest
import yaml

from emi_agent.config import (
    ConfigError,
    InterruptionMode,
    RunMode,
    load_credentials,
    load_settings,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SHIPPED_CONFIG = REPO_ROOT / "config" / "agent.yaml"


def _write_config(tmp_path: Path, overrides: dict | None = None) -> Path:
    """Copy the shipped config into a temp project layout, applying overrides."""
    raw = yaml.safe_load(SHIPPED_CONFIG.read_text(encoding="utf-8"))
    for dotted, value in (overrides or {}).items():
        section, _, key = dotted.partition(".")
        if key:
            raw[section][key] = value
        else:
            raw[section] = value

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    path = config_dir / "agent.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_shipped_config_is_valid() -> None:
    settings = load_settings(SHIPPED_CONFIG)

    assert settings.agent.name == "Meher"
    assert settings.agent.organization == "Lumen Finance"
    assert settings.agent.timezone == "Asia/Kolkata"
    # Measured against matched audio: the Hindi model matches the multilingual one on
    # English and beats it on Hindi digits, which are the turns that must not be misheard.
    assert settings.stt.language == "hi"
    assert settings.tts.language == "auto", "auto is what enables mid-sentence switching"
    assert settings.verification.max_attempts == 2


def test_relative_paths_resolve_against_the_project_root(tmp_path: Path) -> None:
    path = _write_config(tmp_path)

    settings = load_settings(path)

    assert settings.runtime.borrowers_path == tmp_path / "data" / "borrowers.json"
    assert settings.runtime.outcomes_path == tmp_path / "out" / "outcomes.jsonl"


def test_unknown_key_is_an_error_not_a_silent_ignore(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"tts.voise": "meher"})

    with pytest.raises(ConfigError, match="voise"):
        load_settings(path)


def test_unknown_top_level_section_is_rejected(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"telephony": {"provider": "twilio"}})

    with pytest.raises(ConfigError, match="telephony"):
        load_settings(path)


def test_unsupported_sample_rate_is_rejected(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"tts.sample_rate": 22050})

    with pytest.raises(ConfigError, match="sample_rate"):
        load_settings(path)


def test_unknown_timezone_is_rejected(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"agent.timezone": "Asia/Kolkatta"})

    with pytest.raises(ConfigError, match="timezone"):
        load_settings(path)


def test_invalid_enum_value_is_rejected(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"runtime.mode": "telephone"})

    with pytest.raises(ConfigError, match="mode"):
        load_settings(path)


def test_out_of_range_temperature_is_rejected(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"llm.temperature": 5.0})

    with pytest.raises(ConfigError, match="temperature"):
        load_settings(path)


def test_max_delay_below_min_delay_is_rejected(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"turn_detection.max_delay": 0.1})

    with pytest.raises(ConfigError, match="max_delay"):
        load_settings(path)


def test_missing_config_file_is_reported_clearly(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope.yaml")


def test_malformed_yaml_is_reported_clearly(tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("agent: [unclosed", encoding="utf-8")

    with pytest.raises(ConfigError, match="not valid YAML"):
        load_settings(path)


def test_console_mode_needs_only_the_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-key")
    monkeypatch.setenv("SMALLEST_API_KEY", "sm-key")
    for name in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        monkeypatch.delenv(name, raising=False)

    credentials = load_credentials(RunMode.CONSOLE, env_file=None)

    assert credentials.deepgram_api_key == "dg-key"
    assert credentials.livekit_url is None


def test_room_mode_requires_livekit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-key")
    monkeypatch.setenv("SMALLEST_API_KEY", "sm-key")
    for name in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ConfigError, match="LIVEKIT_URL"):
        load_credentials(RunMode.ROOM, env_file=None)


def test_missing_provider_key_names_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-key")
    monkeypatch.delenv("SMALLEST_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="SMALLEST_API_KEY"):
        load_credentials(RunMode.CONSOLE, env_file=None)


def test_blank_credential_counts_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "   ")
    monkeypatch.setenv("SMALLEST_API_KEY", "sm-key")

    with pytest.raises(ConfigError, match="DEEPGRAM_API_KEY"):
        load_credentials(RunMode.CONSOLE, env_file=None)


class TestInterruptionSettings:
    """Interruption handling used to arrive by framework default. It is config now, and
    three of the values deliberately differ from LiveKit's, which is the whole point."""

    def test_the_mode_is_pinned_to_vad(self) -> None:
        """The one value that differs from LiveKit's defaults, and it must not drift back.

        While an adaptive detector exists, LiveKit disables VAD interruption one second
        into each agent turn, leaving a remote classifier as the only thing that can stop
        the agent. On `auto` — which resolves to adaptive in console and dev mode — a
        borrower speaking a full sentence over the agent was not able to interrupt it.
        """
        settings = load_settings(SHIPPED_CONFIG)

        assert settings.interruption.mode is InterruptionMode.VAD

    def test_the_remaining_values_are_livekit_defaults(self) -> None:
        settings = load_settings(SHIPPED_CONFIG)

        assert settings.interruption.enabled is True
        assert settings.interruption.min_duration == 0.5
        assert settings.interruption.min_words == 0
        assert settings.interruption.false_interruption_timeout == 2.0
        assert settings.interruption.resume_false_interruption is True
        assert settings.interruption.discard_audio_if_uninterruptible is True

    def test_auto_leaves_the_mode_key_absent(self, tmp_path: Path) -> None:
        """Absence is what asks the session to choose, so auto must not set a value."""
        from emi_agent.agent import _build_turn_handling

        path = _write_config(tmp_path, {"interruption.mode": "auto"})
        options = _build_turn_handling(load_settings(path))

        assert "mode" not in options["interruption"]

    def test_the_shipped_mode_reaches_livekit(self) -> None:
        """The counterpart: a pinned mode must actually be passed, not dropped like auto."""
        from emi_agent.agent import _build_turn_handling

        options = _build_turn_handling(load_settings(SHIPPED_CONFIG))

        assert options["interruption"]["mode"] == "vad"

    @pytest.mark.parametrize("mode", ["adaptive", "vad"])
    def test_an_explicit_mode_is_passed_through(self, tmp_path: Path, mode: str) -> None:
        from emi_agent.agent import _build_turn_handling

        path = _write_config(tmp_path, {"interruption.mode": mode})

        options = _build_turn_handling(load_settings(path))

        assert options["interruption"]["mode"] == mode

    def test_endpointing_comes_from_the_turn_detection_section(self) -> None:
        from emi_agent.agent import _build_turn_handling

        settings = load_settings(SHIPPED_CONFIG)
        options = _build_turn_handling(settings)

        assert options["endpointing"]["min_delay"] == settings.turn_detection.min_delay
        assert options["endpointing"]["max_delay"] == settings.turn_detection.max_delay

    def test_an_unknown_interruption_key_is_rejected(self, tmp_path: Path) -> None:
        path = _write_config(tmp_path, {"interruption.min_durations": 0.5})

        with pytest.raises(ConfigError, match="min_durations"):
            load_settings(path)

    def test_an_invalid_mode_is_rejected(self, tmp_path: Path) -> None:
        path = _write_config(tmp_path, {"interruption.mode": "aggressive"})

        with pytest.raises(ConfigError, match="mode"):
            load_settings(path)

    def test_an_out_of_range_duration_is_rejected(self, tmp_path: Path) -> None:
        path = _write_config(tmp_path, {"interruption.min_duration": 99.0})

        with pytest.raises(ConfigError, match="min_duration"):
            load_settings(path)
