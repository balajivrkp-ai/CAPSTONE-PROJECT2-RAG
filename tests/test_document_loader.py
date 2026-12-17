from employee_assistant.ingestion.document_loader import load_and_chunk_docs


def test_load_and_chunk_txt_file(tmp_path):
    policy_file = tmp_path / "leave.txt"
    policy_file.write_text("Employees receive annual leave.", encoding="utf-8")

    chunks = load_and_chunk_docs(str(policy_file), chunk_size=500, chunk_overlap=100)

    assert len(chunks) == 1
    assert "annual leave" in chunks[0].page_content


def test_missing_document_location_returns_clear_error(tmp_path):
    missing_folder = tmp_path / "missing_policies"

    try:
        load_and_chunk_docs(str(missing_folder))
    except FileNotFoundError as exc:
        assert "Policy document location was not found" in str(exc)
    else:
        raise AssertionError("Expected FileNotFoundError")
