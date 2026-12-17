from employee_assistant.application.logic import load_config
from employee_assistant.retrieval.faiss import _index_files_exist, get_index_path


def test_project_config_loads_expected_sections():
    config = load_config()

    assert config["llm"]["provider"] in {"openai", "gemini"}
    assert config["hybrid"]["weights"] == [0.6, 0.4]
    assert "fusion" not in config


def test_get_index_path_uses_provider():
    config = {
        "vectordb": {
            "faiss_openai": "/openai/index",
            "faiss_gemini": "/gemini/index",
        }
    }

    assert get_index_path("openai", config) == "/openai/index"
    assert get_index_path("gemini", config) == "/gemini/index"


def test_index_files_exist(tmp_path):
    (tmp_path / "index.faiss").touch()
    (tmp_path / "index.pkl").touch()

    assert _index_files_exist(str(tmp_path))
