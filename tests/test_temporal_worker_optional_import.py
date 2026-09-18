from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

MODULE_NAME = "triple_hybrid_rag.temporal_worker"
SDK_BLOCK_SENTINEL = "blocked-temporalio-secret-sentinel"
DSN_SECRET_SENTINEL = "dsn-secret-sentinel"


def _candidate_src() -> Path:
    return Path(__file__).resolve().parents[1] / "src"


def _run_isolated_python(source: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_candidate_src())
    return subprocess.run(
        [sys.executable, "-c", source],
        check=False,
        cwd=_candidate_src().parents[0],
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
    )


def test_temporal_worker_imports_without_optional_sdk_and_worker_error_is_redacted() -> None:
    script = textwrap.dedent(
        f'''
        from __future__ import annotations

        import importlib.abc
        import json
        import traceback

        class BlockTemporalio(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "temporalio" or fullname.startswith("temporalio."):
                    raise ModuleNotFoundError("{SDK_BLOCK_SENTINEL}")
                return None

        import sys
        sys.meta_path.insert(0, BlockTemporalio())

        import {MODULE_NAME} as module

        request = module.TemporalDBWorkflowInput.from_mapping(
            {{
                "job_id": "job-1",
                "tenant_id": "tenant-a",
                "workflow_name": "cold_path",
                "payload": {{"document_id": "doc-1"}},
            }}
        )
        assert request.job_id == "job-1"
        assert request.payload == {{"document_id": "doc-1"}}

        activities = module.TemporalDBWorkflowActivities(
            dsn="postgresql://user:{DSN_SECRET_SENTINEL}@127.0.0.1/db"
        )
        try:
            module.create_temporal_db_worker(object(), task_queue="queue", activities=activities)
        except RuntimeError as exc:
            rendered = traceback.format_exc()
            assert "Temporal SDK is not installed" in str(exc)
            assert "optional agents extra" in str(exc)
            assert "{SDK_BLOCK_SENTINEL}" not in rendered
            assert "{DSN_SECRET_SENTINEL}" not in rendered
            print(json.dumps({{"ok": True, "message": str(exc)}}))
        else:
            raise AssertionError("create_temporal_db_worker unexpectedly succeeded")
        '''
    )

    result = _run_isolated_python(script)

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload == {
        "ok": True,
        "message": (
            "Temporal SDK is not installed; install the optional agents extra "
            "or install temporalio to create a Temporal worker"
        ),
    }
    assert SDK_BLOCK_SENTINEL not in result.stderr
    assert DSN_SECRET_SENTINEL not in result.stdout
    assert DSN_SECRET_SENTINEL not in result.stderr


def test_temporal_sdk_decorations_and_worker_registration_when_sdk_is_available() -> None:
    pytest.importorskip("temporalio")

    script = textwrap.dedent(
        f"""
        from __future__ import annotations

        import json
        from datetime import timedelta

        import {MODULE_NAME} as module
        from temporalio import activity, workflow
        import temporalio.worker as worker_module

        workflow_definition = workflow._Definition.must_from_class(module.ColdPathTemporalWorkflow)
        activity_definition = activity._Definition.must_from_callable(
            module.TemporalDBWorkflowActivities(dsn="postgresql://user:redacted@127.0.0.1/db").run_db_workflow
        )
        assert workflow_definition.name == "cold_path"
        assert activity_definition.name == module.RUN_DB_WORKFLOW_ACTIVITY

        class CapturingWorker:
            def __init__(self, client, **kwargs):
                self.client = client
                self.kwargs = kwargs

        worker_module.Worker = CapturingWorker
        activities = module.TemporalDBWorkflowActivities(dsn="postgresql://user:redacted@127.0.0.1/db")
        client = object()
        worker = module.create_temporal_db_worker(
            client,
            task_queue="task-q",
            activities=activities,
            graceful_shutdown_timeout=timedelta(seconds=3),
        )
        assert isinstance(worker, CapturingWorker)
        assert worker.client is client
        assert worker.kwargs["task_queue"] == "task-q"
        assert worker.kwargs["workflows"] == [module.ColdPathTemporalWorkflow]
        assert worker.kwargs["activities"] == [activities.run_db_workflow]
        assert worker.kwargs["graceful_shutdown_timeout"] == timedelta(seconds=3)
        passthrough = worker.kwargs["workflow_runner"].restrictions.passthrough_modules
        assert "triple_hybrid_rag" in passthrough
        assert "triple_hybrid_rag.temporal_worker" in passthrough
        print(json.dumps({{"workflow": workflow_definition.name, "activity": activity_definition.name}}))
        """
    )

    result = _run_isolated_python(script)

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload == {
        "workflow": "cold_path",
        "activity": "triple_hybrid_rag.run_db_workflow",
    }
