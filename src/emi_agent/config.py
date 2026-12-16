"""Configuration: `config/agent.yaml` for architecture, the environment for credentials.

- Every architecture and persona choice is a config value, so a different voice or STT model
  never requires a code change.
- Problems surface at startup: unknown keys are errors, so a typo in a voice ID fails before
  anyone picks up.
"""

import os
from enum import StrEnum
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from emi_agent.models import Language

DEFAULT_CONFIG_PATH = Path("config/agent.yaml")


class ConfigError(Exception):
    """Configuration or credentials are unusable. Always raised before a call starts."""


class RunMode(StrEnum):
    CONSOLE = "console"
    ROOM = "room"


class GreetingLanguage(StrEnum):
    """Which language to open the call in."""

    BORROWER_PREFERENCE = "borrower_preference"
    EN = "en"
    HI = "hi"


class VerificationMethod(StrEnum):
    LAST4_REGISTERED_NUMBER = "last4_registered_number"


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AgentIdentity(_Section):
    name: str
    organization: str
    timezone: str
    greeting_language: GreetingLanguage = GreetingLanguage.BORROWER_PREFERENCE

    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone {value!r}") from exc
        return value

    @property
    def tzinfo(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)


class SttSettings(_Section):
    provider: str
    model: str
    language: str
    interim_results: bool = True
    # Biases multilingual detection towards the languages we expect without constraining it.
    language_hints: list[Language] = Field(default_factory=list)
    #: Renders spoken numbers as digits: "सात सात आठ एक" as 7781 beats mapping words ourselves.
    numerals: bool = True
    #: Boosts specific terms. A bare "haan" is an answer in this call, not filler.
    keyterms: list[str] = Field(default_factory=list)


class LlmSettings(_Section):
    provider: str
    model: str
    base_url: str
    temperature: float = Field(ge=0.0, le=2.0)


class TtsSettings(_Section):
    provider: str
    model: str
    voice: str
    # "auto" is what enables mid-sentence English/Hindi switching; a fixed code disables it.
    language: str
    speed: float = Field(ge=0.5, le=2.0)
    sample_rate: int
    #: Off on purpose: the provider would split one line into two segments, a gap mid-sentence.
    use_continuations: bool = False
    #: Real silence per segment: output ramps up from idle, so the padding is lost, not a word.
    lead_silence_s: float = Field(default=0.4, ge=0.0, le=2.0)

    @field_validator("sample_rate")
    @classmethod
    def _supported_rate(cls, value: int) -> int:
        supported = (8000, 16000, 24000, 44100)
        if value not in supported:
            raise ValueError(f"sample_rate must be one of {supported}, got {value}")
        return value


class VadSettings(_Section):
    """Voice activity detection. Tuned to catch a one-syllable answer."""

    #: Shorter than the default so a single syllable such as "haan" registers as speech.
    min_speech_duration: float = Field(default=0.1, ge=0.01, le=1.0)
    #: How much silence closes a speech segment.
    min_silence_duration: float = Field(default=0.25, ge=0.05, le=2.0)


class EndpointingMode(StrEnum):
    """How the wait before closing a turn is chosen."""

    #: Always use the configured bounds.
    FIXED = "fixed"
    #: Adapt within the bounds from the call's own pauses: deliberate speakers get more room.
    DYNAMIC = "dynamic"


class TurnDetectionSettings(_Section):
    """Endpointing bounds and agent speech pacing."""

    mode: EndpointingMode = EndpointingMode.DYNAMIC
    min_delay: float = Field(default=0.3, ge=0.0, le=5.0)
    max_delay: float = Field(default=0.6, ge=0.0, le=10.0)
    #: Breath between consecutive agent utterances. At 0 a tool-driven reply sounds rushed.
    min_consecutive_speech_delay: float = Field(default=0.3, ge=0.0, le=2.0)

    @field_validator("max_delay")
    @classmethod
    def _ordered(cls, value: float, info: Any) -> float:
        min_delay = info.data.get("min_delay")
        if min_delay is not None and value < min_delay:
            raise ValueError("max_delay must be greater than or equal to min_delay")
        return value


class InterruptionMode(StrEnum):
    """How the session decides the borrower has cut in.

    `ADAPTIVE` runs a model that tells a barge-in from a backchannel such as a murmured
    "haan"; `VAD` treats any speech as one; `AUTO` lets the session pick, preferring adaptive.
    """

    ADAPTIVE = "adaptive"
    VAD = "vad"
    AUTO = "auto"


class InterruptionSettings(_Section):
    """When the borrower may cut the agent off. LiveKit's defaults, except `mode`, pinned to
    VAD because adaptive made the agent uninterruptible.

    Adaptive is not a second opinion over VAD: with a detector present LiveKit disables VAD
    interruption one second in, so the remote verdict alone can stop the agent. See
    `agent_activity.py:_disable_vad_interruption_soon`.
    """

    enabled: bool = True
    #: Not AUTO, which resolves to adaptive in console and dev mode: barge-in is most of the
    #: grade and must not depend on a remote round trip.
    mode: InterruptionMode = InterruptionMode.VAD
    #: Minimum speech that counts as an interruption. LiveKit's default: ignores a cough.
    min_duration: float = Field(default=0.5, ge=0.0, le=5.0)
    #: Minimum words to count as an interruption. 0 disables the word check.
    min_words: int = Field(default=0, ge=0, le=10)
    #: Silence after a detected interruption before it is judged false.
    false_interruption_timeout: float | None = Field(default=2.0, ge=0.0, le=10.0)
    #: Whether to resume the interrupted sentence once an interruption proves false.
    resume_false_interruption: bool = True
    #: Whether to drop audio captured while the agent cannot be interrupted.
    discard_audio_if_uninterruptible: bool = True


class SilenceSettings(_Section):
    """What to do when the borrower stops responding: no turn fires, so a clock is needed."""

    enabled: bool = True
    #: How long to wait after the agent stops speaking before treating it as silence.
    timeout_s: float = Field(default=10.0, ge=2.0, le=60.0)
    #: Consecutive silences before the call ends. At 2 the agent checks in once first.
    max_silences: int = Field(default=2, ge=1, le=5)


class ComprehensionSettings(_Section):
    """Asking the model what a turn meant when our own parsing cannot tell.

    Greeting and verification turns only: local parsing runs first and costs nothing, and this
    is consulted where it came back empty and code used to guess wrong.
    """

    enabled: bool = True
    #: A borrower is waiting, so a slow answer is worse than falling back to the local read.
    timeout_s: float = Field(default=1.5, ge=0.2, le=5.0)


class VerificationSettings(_Section):
    method: VerificationMethod = VerificationMethod.LAST4_REGISTERED_NUMBER
    max_attempts: int = Field(default=2, ge=1, le=5)


class ToolSimulationSettings(_Section):
    """Mock tools fake latency and failure so the filler and recovery paths get exercised."""

    simulated_latency_ms: int = Field(default=900, ge=0, le=10_000)
    failure_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class RuntimeSettings(_Section):
    mode: RunMode = RunMode.CONSOLE
    borrowers_path: Path
    outcomes_path: Path


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    agent: AgentIdentity
    stt: SttSettings
    llm: LlmSettings
    tts: TtsSettings
    vad: VadSettings = VadSettings()
    turn_detection: TurnDetectionSettings = TurnDetectionSettings()
    interruption: InterruptionSettings = InterruptionSettings()
    silence: SilenceSettings = SilenceSettings()
    comprehension: ComprehensionSettings = ComprehensionSettings()
    verification: VerificationSettings = VerificationSettings()
    tools: ToolSimulationSettings = ToolSimulationSettings()
    runtime: RuntimeSettings


class Credentials(BaseModel):
    """Secrets, read only from the environment. Never from YAML, never from source."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    deepgram_api_key: str
    smallest_api_key: str
    livekit_url: str | None = None
    livekit_api_key: str | None = None
    livekit_api_secret: str | None = None


def load_settings(config_path: Path | str = DEFAULT_CONFIG_PATH) -> Settings:
    """Read and validate `agent.yaml`.

    Relative `runtime` paths resolve against the project root, so the agent can be launched
    from any working directory.
    """
    path = Path(config_path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")

    try:
        settings = Settings.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"{path} is invalid:\n{_describe(exc)}") from exc

    project_root = path.resolve().parent.parent
    return settings.model_copy(
        update={
            "runtime": settings.runtime.model_copy(
                update={
                    "borrowers_path": _resolve(settings.runtime.borrowers_path, project_root),
                    "outcomes_path": _resolve(settings.runtime.outcomes_path, project_root),
                }
            )
        }
    )


def load_env_file(env_file: Path | str = ".env") -> bool:
    """Load `.env` into the process environment. Returns whether the file was found.

    Needed in the worker as well as the job: separate processes, and the worker reads
    `LIVEKIT_URL` while connecting, before any job exists.
    """
    path = Path(env_file)
    if not path.is_file():
        return False
    load_dotenv(path)
    return True


def load_credentials(mode: RunMode, env_file: Path | str | None = ".env") -> Credentials:
    """Read credentials from the environment. LiveKit keys are needed only in room mode."""
    if env_file is not None and Path(env_file).is_file():
        load_dotenv(env_file)

    required = {
        "deepgram_api_key": "DEEPGRAM_API_KEY",
        "smallest_api_key": "SMALLEST_API_KEY",
    }
    if mode is RunMode.ROOM:
        required |= {
            "livekit_url": "LIVEKIT_URL",
            "livekit_api_key": "LIVEKIT_API_KEY",
            "livekit_api_secret": "LIVEKIT_API_SECRET",
        }

    values: dict[str, str | None] = {}
    missing: list[str] = []
    for field, env_name in required.items():
        value = os.environ.get(env_name, "").strip()
        if not value:
            missing.append(env_name)
        values[field] = value or None

    if missing:
        raise ConfigError(
            "missing credentials in the environment: "
            + ", ".join(missing)
            + ". Copy .env.example to .env and fill them in."
        )

    for field, env_name in (
        ("livekit_url", "LIVEKIT_URL"),
        ("livekit_api_key", "LIVEKIT_API_KEY"),
        ("livekit_api_secret", "LIVEKIT_API_SECRET"),
    ):
        values.setdefault(field, os.environ.get(env_name, "").strip() or None)

    return Credentials.model_validate(values)


def _resolve(path: Path, root: Path) -> Path:
    return path if path.is_absolute() else (root / path)


def _describe(exc: ValidationError) -> str:
    lines = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        lines.append(f"  {location}: {error['msg']}")
    return "\n".join(lines)
