import pytest

from gesture_control.config import Config


def test_defaults_are_available_without_a_file():
    cfg = Config()
    assert cfg.get("pointer.margin") == pytest.approx(0.15)
    assert cfg.get("tracker.num_hands") == 2


def test_partial_override_keeps_the_other_defaults():
    cfg = Config({"pointer": {"margin": 0.25}})
    assert cfg.get("pointer.margin") == pytest.approx(0.25)
    assert cfg.get("pointer.mirror") is True


def test_dotted_get_returns_a_default_for_missing_keys():
    assert Config().get("does.not.exist", "fallback") == "fallback"


def test_load_reads_the_shipped_config():
    cfg = Config.load("configs/config.yaml")
    assert cfg.get("gestures.pinch_ratio") == pytest.approx(0.42)
    assert cfg.get("commands.thumb_up") == "enter"


def test_load_rejects_a_missing_file():
    with pytest.raises(FileNotFoundError):
        Config.load("configs/nope.yaml")


def test_item_access_matches_get():
    cfg = Config()
    assert cfg["modes.start"] == cfg.get("modes.start")
