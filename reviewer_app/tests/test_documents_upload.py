"""Unit tests for the document upload route's stored path scheme.

Run from reviewer_app/ as the working directory:
  python3 -m unittest tests.test_documents_upload

Pins the path-scheme contract that caused a prod incident: the Lakebase
row's file_path must be the dbfs: URI form (matching Auto Loader's path
column in gold_extraction_labels_sync.document_path, which status sync and
the streamed-doc backfill join on by exact string equality), while the
Files API upload must receive the bare /Volumes/... POSIX form. A bare
/Volumes/... row never matches gold: it stays 'processing' forever and the
backfill inserts a duplicate row for the same file.
"""

from __future__ import annotations

import asyncio
import os
import sys
import types
import unittest
from unittest.mock import AsyncMock, MagicMock

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)

from fastapi import BackgroundTasks  # noqa: E402

from tests._isolation import IsolatedModules  # noqa: E402


def _install_config_stub() -> None:
    """Stub config before routes.documents imports `settings` (the real module
    reads deployment env at import time)."""
    cfg = types.ModuleType("config")

    class _Settings:
        lakercm_schema = "lakercm"
        catalog = "test_catalog"
        lakercm_schema = "test_schema"
        pipeline_id = "pipeline-must-not-be-started"
        # The ingest job the upload's background task runs.
        documents_refresh_job_id = "4242"
        # Required by services.lakehouse_db at import time (routes.documents →
        # dependencies → lakehouse_db); this test never reads them.
        auto_verdict_threshold = 0.85
        automated_reviewer_email = "<automated>"

        def get_warehouse_id(self):
            return "wh-test"

    cfg.settings = _Settings()  # type: ignore[attr-defined]
    sys.modules["config"] = cfg


# The stub is live only while this module's tests run; installed at import time
# (and only "if not already there") it leaked, or lost to another module's.
_ISOLATION = IsolatedModules()
documents = None


def setUpModule():
    global documents
    _ISOLATION.start(purge_first_party=True)
    _install_config_stub()
    import routes.documents as stubbed_documents

    documents = stubbed_documents


def tearDownModule():
    _ISOLATION.stop()


def _fake_upload_file(name="referral_test.png", content=b"\x89PNG fake bytes"):
    f = MagicMock()
    f.filename = name
    f.content_type = "image/png"
    f.read = AsyncMock(return_value=content)
    f.close = AsyncMock()
    return f


class UploadPathSchemeTest(unittest.TestCase):
    def setUp(self):
        self._orig_get_email = documents.get_current_user_email
        documents.get_current_user_email = lambda request: "tester@x.com"

    def tearDown(self):
        documents.get_current_user_email = self._orig_get_email

    def test_stored_file_path_is_dbfs_uri_and_upload_is_posix(self):
        db = MagicMock()
        db.find_document_by_content_hash.return_value = None
        db.create_document_record.return_value = "new-doc-id"
        client = MagicMock()

        response = asyncio.run(
            documents.upload_document(
                request=MagicMock(),
                background_tasks=BackgroundTasks(),
                file=_fake_upload_file(),
                document_type=None,
                notes=None,
                workspace_client=client,
                db=db,
            )
        )

        # Files API gets the bare POSIX volume path.
        upload_kwargs = client.files.upload.call_args.kwargs
        posix_path = upload_kwargs["file_path"]
        self.assertTrue(
            posix_path.startswith(
                "/Volumes/test_catalog/test_schema/documents_input/tester_"
            ),
            posix_path,
        )
        self.assertTrue(posix_path.endswith("_referral_test.png"), posix_path)

        # Lakebase row gets the dbfs: URI form of the SAME path — the exact
        # string Auto Loader records as document_path.
        record = db.create_document_record.call_args.args[0]
        self.assertEqual(record["file_path"], f"dbfs:{posix_path}")
        self.assertEqual(record["document_name"], "referral_test.png")
        self.assertEqual(record["processing_status"], "processing")

        # Response keeps the POSIX form and reports processing.
        self.assertEqual(response.volume_path, posix_path)
        self.assertEqual(response.status, "processing")
        self.assertEqual(response.id, "new-doc-id")


class UploadRunsTheIngestJobTest(unittest.TestCase):
    """The upload starts lakercm-documents-refresh, never the pipeline alone."""

    def setUp(self):
        self._orig_get_email = documents.get_current_user_email
        documents.get_current_user_email = lambda request: "tester@x.com"

    def tearDown(self):
        documents.get_current_user_email = self._orig_get_email

    def _upload_and_run_background(self, client):
        db = MagicMock()
        db.find_document_by_content_hash.return_value = None
        db.create_document_record.return_value = "new-doc-id"
        background = BackgroundTasks()
        asyncio.run(
            documents.upload_document(
                request=MagicMock(),
                background_tasks=background,
                file=_fake_upload_file(),
                document_type=None,
                notes=None,
                workspace_client=client,
                db=db,
            )
        )
        # Nothing ran before the response; now run what was queued after it.
        client.jobs.run_now.assert_not_called()
        asyncio.run(background())

    def test_the_background_task_runs_the_job_tagged_upload(self):
        client = MagicMock()
        client.jobs.list_runs.return_value = iter([])
        self._upload_and_run_background(client)
        client.jobs.run_now.assert_called_once_with(
            job_id=4242, job_parameters={"trigger_source": "upload"}
        )
        client.pipelines.start_update.assert_not_called()

    def test_a_queued_run_takes_the_upload_instead(self):
        from databricks.sdk.service import jobs as sdk_jobs

        queued = sdk_jobs.BaseRun(
            run_id=7,
            state=sdk_jobs.RunState(life_cycle_state=sdk_jobs.RunLifeCycleState.QUEUED),
        )
        client = MagicMock()
        client.jobs.list_runs.return_value = iter([queued])
        self._upload_and_run_background(client)
        client.jobs.list_runs.assert_called_once_with(job_id=4242, active_only=True)
        client.jobs.run_now.assert_not_called()
        client.pipelines.start_update.assert_not_called()


class PreviewSlotUploadTest(unittest.TestCase):
    """A preview slot's reviewer reads dev's catalog: an upload would write dev's volume."""

    def setUp(self):
        self._orig_get_email = documents.get_current_user_email
        documents.get_current_user_email = lambda request: "tester@x.com"
        self._orig_app = os.environ.get("DATABRICKS_APP_NAME")

    def tearDown(self):
        documents.get_current_user_email = self._orig_get_email
        if self._orig_app is None:
            os.environ.pop("DATABRICKS_APP_NAME", None)
        else:
            os.environ["DATABRICKS_APP_NAME"] = self._orig_app

    def _upload(self):
        db = MagicMock()
        db.find_document_by_content_hash.return_value = None
        db.create_document_record.return_value = "new-doc-id"
        client = MagicMock()
        call = documents.upload_document(
            request=MagicMock(),
            background_tasks=BackgroundTasks(),
            file=_fake_upload_file(),
            document_type=None,
            notes=None,
            workspace_client=client,
            db=db,
        )
        return call, client, db

    def test_a_slot_refuses_the_upload_before_touching_the_volume(self):
        from fastapi import HTTPException

        for app in ("lakercm-pv1", "lakercm-pv2", "lakercm-pv3"):
            with self.subTest(app=app):
                os.environ["DATABRICKS_APP_NAME"] = app
                call, client, db = self._upload()
                with self.assertRaises(HTTPException) as ctx:
                    asyncio.run(call)
                self.assertEqual(ctx.exception.status_code, 403)
                client.files.upload.assert_not_called()
                db.create_document_record.assert_not_called()

    def test_dev_prod_and_unset_still_upload(self):
        for app in ("lakercm-dev", "lakercm", "lakercm-agent-pv1", "lakercm-pv4", None):
            with self.subTest(app=app):
                if app is None:
                    os.environ.pop("DATABRICKS_APP_NAME", None)
                else:
                    os.environ["DATABRICKS_APP_NAME"] = app
                call, client, _db = self._upload()
                asyncio.run(call)
                client.files.upload.assert_called_once()


class UntrustedUploadTest(unittest.TestCase):
    """The client chooses the filename and the body: neither may steer the write
    or the server's memory."""

    def setUp(self):
        self._orig_get_email = documents.get_current_user_email
        documents.get_current_user_email = lambda request: "tester@x.com"

    def tearDown(self):
        documents.get_current_user_email = self._orig_get_email

    def _upload(self, file):
        db = MagicMock()
        db.find_document_by_content_hash.return_value = None
        db.create_document_record.return_value = "new-doc-id"
        client = MagicMock()
        call = documents.upload_document(
            request=MagicMock(),
            background_tasks=BackgroundTasks(),
            file=file,
            document_type=None,
            notes=None,
            workspace_client=client,
            db=db,
        )
        return call, client, db

    def test_a_filename_with_directories_stays_in_documents_input(self):
        for name in (
            "../../../other_volume/evil.png",
            "..\\..\\..\\other_volume\\evil.png",
            "/Volumes/test_catalog/test_schema/other_volume/evil.png",
        ):
            with self.subTest(name=name):
                call, client, db = self._upload(_fake_upload_file(name=name))
                asyncio.run(call)
                path = client.files.upload.call_args.kwargs["file_path"]
                folder, _, leaf = path.rpartition("/")
                self.assertEqual(
                    folder, "/Volumes/test_catalog/test_schema/documents_input"
                )
                self.assertTrue(leaf.startswith("tester_"), leaf)
                self.assertTrue(leaf.endswith("_evil.png"), leaf)
                self.assertNotIn("..", leaf)
                # The row keeps the name the reviewer uploaded, for display.
                record = db.create_document_record.call_args.args[0]
                self.assertEqual(record["document_name"], name)

    def test_a_long_filename_keeps_the_extension_bronze_reads(self):
        # A cut at 150 characters that includes the extension drops a
        # 155-character PDF name's ".pdf". The upload gets a 200, but
        # bronze_doc_parsed.sql reads only these suffixes, so the document is
        # never parsed and stays 'processing'.
        types_by_suffix = {
            ".pdf": "application/pdf",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
        }
        for name in (
            "r" * 151 + ".pdf",
            "r" * 400 + ".PDF",
            "s" * 151 + ".jpeg",
            "t" * 160 + ".png",
            "u" * 147 + ".Jpg",
        ):
            with self.subTest(name=name):
                suffix = "." + name.rsplit(".", 1)[1]
                file = _fake_upload_file(name=name)
                file.content_type = types_by_suffix[suffix.lower()]
                call, client, db = self._upload(file)
                asyncio.run(call)
                leaf = client.files.upload.call_args.kwargs["file_path"].rsplit("/")[-1]
                segment = leaf.split("_", 3)[3]  # tester_<date>_<time>_<segment>
                self.assertEqual(len(segment), 150, leaf)
                self.assertTrue(segment.endswith(suffix), leaf)
                self.assertTrue(segment.startswith(name[:100]), leaf)
                self.assertTrue(documents.ingest_poll.is_ingest_file(leaf), leaf)
                record = db.create_document_record.call_args.args[0]
                self.assertEqual(record["document_name"], name)

    def test_the_body_is_read_only_up_to_the_cap(self):
        file = _fake_upload_file()
        call, client, _db = self._upload(file)
        asyncio.run(call)
        file.read.assert_awaited_once_with(10 * 1024 * 1024 + 1)

    def test_an_oversized_upload_is_refused_before_the_volume(self):
        from fastapi import HTTPException

        big = b"\x89PNG" + b"0" * (10 * 1024 * 1024)
        call, client, db = self._upload(_fake_upload_file(content=big))
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(call)
        self.assertEqual(ctx.exception.status_code, 400)
        client.files.upload.assert_not_called()
        db.create_document_record.assert_not_called()


class FileNameHelpersTest(unittest.TestCase):
    def test_safe_path_segment(self):
        for raw, want in (
            ("referral.pdf", "referral.pdf"),
            ("../../x/y.pdf", "y.pdf"),
            ("..\\..\\y.pdf", "y.pdf"),
            (".hidden.pdf", "hidden.pdf"),
            ("..", "document"),
            ("a b (1).pdf", "a_b_1_.pdf"),
            ("résumé.pdf", "r_sum_.pdf"),
            ("", "document"),
            (None, "document"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(documents.safe_path_segment(raw), want)
        self.assertEqual(len(documents.safe_path_segment("a" * 400 + ".pdf")), 150)
        self.assertEqual(documents.safe_path_segment("", "user"), "user")

    def test_a_long_name_is_cut_in_its_stem_never_its_suffix(self):
        # The suffixes kept whole are ingest_poll.INGEST_SUFFIXES, the list
        # scripts/tests/test_load_chunks_exit.py pins to bronze_doc_parsed.sql's
        # glob (BronzeGlobCaseTest), so the three can't drift apart.
        poll = documents.ingest_poll
        for suffix in poll.INGEST_SUFFIXES:
            for spelled in (suffix, suffix.upper(), suffix.capitalize()):
                for length in (151, 155, 300):
                    name = "a" * (length - len(spelled)) + spelled
                    with self.subTest(name=name):
                        got = documents.safe_path_segment(name)
                        self.assertEqual(len(got), 150)
                        self.assertEqual(got, "a" * (150 - len(spelled)) + spelled)
                        self.assertTrue(poll.is_ingest_file(got), got)
        # Up to 150 characters, a name is kept as it is.
        exact = "b" * 146 + ".pdf"
        self.assertEqual(documents.safe_path_segment(exact), exact)
        # Sanitized first, then cut: the suffix is the cleaned name's.
        self.assertEqual(
            documents.safe_path_segment("é-" * 100 + ".pdf"), "_-" * 73 + ".pdf"
        )
        # A suffix bronze doesn't read is cut like the rest of the name, as
        # before: the file isn't ingested either way.
        self.assertEqual(documents.safe_path_segment("c" * 200 + ".docx"), "c" * 150)

    def test_inline_disposition_quotes_nothing_it_should_not(self):
        value = documents.inline_disposition('a"b\\c\r\nd é.pdf')
        plain = value.split(";")[1]
        self.assertEqual(plain, ' filename="a_b_c__d _.pdf"')
        self.assertIn("filename*=UTF-8''a%22b%5Cc%0D%0Ad%20%C3%A9.pdf", value)
        self.assertNotIn("\n", value)
        self.assertNotIn("\r", value)


if __name__ == "__main__":
    unittest.main()
