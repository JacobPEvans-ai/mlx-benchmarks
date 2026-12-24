import json

import pytest
from confkit import cli, settings


def test_default_values():
    assert settings.DEFAULTS == {
        "host": "example.com",
        "port": 8080,
        "timeout": 30.0,
        "tags": [],
        "verbose": False,
        "retry.max": 3,
    }


def test_port_validation():
    assert settings.validate_value("port", 8080) == 8080
    with pytest.raises(ValueError):
        settings.validate_value("port", 0)


def test_render_defaults():
    data = json.loads(cli.render(settings.DEFAULTS))
    assert data["host"] == "example.com"
    assert data["tags"] == []
    assert data["retry"] == {"max": 3}
