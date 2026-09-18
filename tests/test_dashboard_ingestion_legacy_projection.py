from dashboard.backend.main import (
    _dashboard_ingestion_job_payload,
    _dashboard_ingestion_job_row_to_model,
)


def test_completed_legacy_job_does_not_invent_pending_extraction() -> None:
    job = _dashboard_ingestion_job_row_to_model(
        {
            "tenant_id": "tenant-a",
            "job_id": "legacy-complete",
            "status": "completed",
            "payload": {"file_name": "internal-id_scan.pdf", "file_type": "pdf"},
            "metadata": {"result": {"pages": 1}},
        }
    )
    assert job.content_status == "ready"
    assert job.extraction_status == "unknown"
    assert job.graph_status == "unknown"
    assert job.terminal_result == {"pages": 1}


def test_legacy_extraction_evidence_and_public_original_filename_are_preserved() -> None:
    job = _dashboard_ingestion_job_row_to_model(
        {
            "tenant_id": "tenant-a",
            "job_id": "legacy-skipped",
            "status": "completed",
            "payload": {"file_name": "internal-id_scan.pdf", "file_type": "pdf"},
            "metadata": {
                "result": {"entity_extraction_status": "skipped"},
                "accepted_metadata": {"original_filename": "scan.pdf"},
            },
        }
    )
    assert job.extraction_status == "skipped"
    assert job.graph_status == "disabled"
    assert _dashboard_ingestion_job_payload(job)["file_name"] == "scan.pdf"
    assert job.file_name == "internal-id_scan.pdf"


def test_cancelled_durable_job_is_terminal_failure_on_public_ingestion_surface() -> None:
    job = _dashboard_ingestion_job_row_to_model(
        {
            "tenant_id": "tenant-a",
            "job_id": "cancelled-queued",
            "status": "cancelled",
            "error": "Operator cancelled the queued ingestion",
            "payload": {"file_name": "scan.pdf", "file_type": "pdf"},
            "metadata": {},
        }
    )
    assert job.status == "failed"
    assert job.terminal_result is None
    assert job.error == "Operator cancelled the queued ingestion"
    assert job.extraction_status == "unknown"
