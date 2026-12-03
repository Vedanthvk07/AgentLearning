from shopassist import config


def test_models_read_from_env(monkeypatch):
    # Dummy key: constructing clients doesn't call the API, so no real key is needed.
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("MODEL", "main-model")
    monkeypatch.setenv("FAST_MODEL", "fast-model")
    monkeypatch.setenv("EMBED_MODEL", "embed-model")

    assert config.get_model().model_name == "main-model"
    assert config.get_model(fast=True).model_name == "fast-model"
    assert config.get_embeddings().model == "embed-model"
