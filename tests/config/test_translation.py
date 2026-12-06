import pytest
from pydantic import ValidationError

from vspeech.config import Config
from vspeech.config import PlamoConfig
from vspeech.config import PlamoForm
from vspeech.config import TranslationConfig
from vspeech.config import TranslationWorkerType


def test_worker_type_defaults_to_gcp():
    assert TranslationConfig().worker_type is TranslationWorkerType.GCP
    cfg = Config.model_validate({"translation": {"enable": True}})
    assert cfg.translation.worker_type is TranslationWorkerType.GCP


def test_plamo_section_defaults_when_omitted():
    cfg = Config.model_validate({"translation": {"worker_type": "PLAMO"}})
    assert cfg.translation.worker_type is TranslationWorkerType.PLAMO
    assert cfg.plamo.base_url == "http://127.0.0.1:8000"
    assert cfg.plamo.model == "plamo-3-translate"
    assert cfg.plamo.form is None
    assert cfg.plamo.request_timeout == 5.0
    assert cfg.plamo.max_retry_count == 1
    assert cfg.plamo.retry_delay_sec == 0.5
    assert cfg.plamo.max_tokens == 512


def test_plamo_section_reads_every_key():
    cfg = Config.model_validate(
        {
            "translation": {"worker_type": "PLAMO"},
            "plamo": {
                "base_url": "http://example.invalid:9000",
                "model": "m",
                "form": "polite",
                "request_timeout": 3.5,
                "max_retry_count": 0,
                "retry_delay_sec": 0.0,
                "max_tokens": 64,
            },
        }
    )
    assert cfg.plamo == PlamoConfig(
        base_url="http://example.invalid:9000",
        model="m",
        form=PlamoForm.POLITE,
        request_timeout=3.5,
        max_retry_count=0,
        retry_delay_sec=0.0,
        max_tokens=64,
    )


@pytest.mark.parametrize("form", ["plain", "polite"])
def test_form_accepts_plain_and_polite(form: str):
    assert PlamoConfig.model_validate({"form": form}).form is PlamoForm(form)


def test_form_rejects_other_values():
    with pytest.raises(ValidationError):
        PlamoConfig.model_validate({"form": "casual"})


def test_worker_type_rejects_unknown():
    with pytest.raises(ValidationError):
        TranslationConfig.model_validate({"worker_type": "DEEPL"})


@pytest.mark.parametrize(
    "key,value",
    [
        ("request_timeout", 0),
        ("request_timeout", -1.0),
        ("max_tokens", 0),
        ("max_tokens", -1),
        ("max_retry_count", -1),
        ("retry_delay_sec", -0.1),
    ],
)
def test_plamo_bounds_rejected(key: str, value: float):
    with pytest.raises(ValidationError):
        PlamoConfig.model_validate({key: value})


def test_plamo_rejects_unknown_keys():
    # A mistyped key (e.g. `from` for `form`) must not be silently dropped.
    with pytest.raises(ValidationError, match="from"):
        Config.model_validate({"plamo": {"from": "polite"}})
