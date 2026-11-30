from pathlib import Path
import tempfile
import unittest

import httpx

from ingestion.downloader import DownloadConfig, Downloader, download_papers
from literature_fixtures import pdf_bytes, populate, record, write_input


class SimulatedClock:
    def __init__(self):
        self.now = 1000000
        self.sleeps = []

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class DownloadTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.repo, self.run_id = populate(self.root)
        self.addCleanup(self.repo.db.close)
        self.paper, = self.repo.versions()
        self.body = pdf_bytes()
        self.config = DownloadConfig(interval=0, attempts=2)
        self.calls = []

    def client(self, handle):
        def transport(request):
            self.calls.append(str(request.url))
            return handle(request)
        client = httpx.Client(transport=httpx.MockTransport(transport))
        self.addCleanup(client.close)
        return client

    def run_download(self, handle, **kwargs):
        return download_papers(self.repo, self.root, self.run_id, [self.paper],
                               client=self.client(handle), config=self.config, **kwargs)

    def test_stream_success_then_hash_verified_cache(self):
        def valid(_):
            return httpx.Response(200, headers={"Content-Type": "application/pdf"}, content=self.body)
        self.assertEqual(self.run_download(valid)["success"], 1)
        artifact = self.repo.get_artifact(self.paper["version_id"], "pdf")
        self.assertEqual((self.root / artifact.path).read_bytes(), self.body)
        self.assertEqual(self.run_download(valid)["skipped"], 1)
        self.assertEqual(len(self.calls), 1)
        (self.root / artifact.path).write_bytes(self.body + b"modified")
        self.assertEqual(self.run_download(valid)["success"], 1)
        self.assertEqual(len(self.calls), 2)
        self.assertIn("invalid_cache", [e["outcome"] for e in self.repo.events()])

    def test_follows_retry_after_for_503(self):
        responses = iter([
            httpx.Response(503, headers={"Retry-After": "7"}),
            httpx.Response(200, content=self.body),
        ])
        clock = SimulatedClock()
        data = Downloader(self.root, self.client(lambda _: next(responses)), self.config,
                          clock=lambda: clock.now, sleep=clock.sleep)
        artifact = data.fetch(self.paper, lambda *_args, **_kwargs: None)
        self.assertEqual(artifact.status, "success")
        self.assertEqual(clock.sleeps, [7])

    def test_sustained_429_stops_the_batch(self):
        self.repo.ingest(write_input(self.root, [record("2408.13687v1")]), self.run_id)
        reports = download_papers(
            self.repo, self.root, self.run_id, list(self.repo.versions()),
            client=self.client(lambda _: httpx.Response(429)), config=self.config,
        )
        self.assertEqual((reports["failed"], reports["not_attempted"]), (1, 1))
        self.assertEqual(len(self.calls), 2)

    def test_retry_after_can_defer_without_sleep_or_second_request(self):
        reports = self.run_download(lambda _: httpx.Response(503, headers={"Retry-After": "300"}))
        self.assertEqual(reports["failed"], 1)
        self.assertEqual(len(self.calls), 1)
        self.assertIn("Retry-After", self.repo.get_artifact(self.paper["version_id"], "pdf").error_message)

    def test_timeout_persists_failure(self):
        def timeout(request):
            raise httpx.ReadTimeout("simulated timeout", request=request)
        self.assertEqual(self.run_download(timeout)["failed"], 1)
        failure = self.repo.get_artifact(self.paper["version_id"], "pdf")
        self.assertEqual(failure.error_type, "ReadTimeout")
        self.assertEqual(len(self.calls), 2)

    def test_html_and_truncated_pdf_are_rejected(self):
        for response in (
            httpx.Response(200, headers={"Content-Type": "application/pdf"}, content=b"<html>Oops</html>"),
            httpx.Response(200, content=self.body[:80]),
        ):
            with self.subTest(response=response):
                self.assertEqual(self.run_download(lambda _: response)["failed"], 1)
                self.assertEqual(self.repo.get_artifact(self.paper["version_id"], "pdf").error_type, "InvalidPDF")
                self.assertFalse(list(self.root.glob("raw/pdf/*.pdf")))

    def test_bytes_limit_enforced_with_and_without_content_length(self):
        self.config = DownloadConfig(interval=0, max_bytes=32)
        for headers in ({"Content-Length": "500"}, {}):
            with self.subTest(headers=headers):
                def stream():
                    yield b"a" * 100
                response = httpx.Response(200, headers=headers, content=stream())
                self.assertEqual(self.run_download(lambda _: response)["failed"], 1)
                self.assertEqual(self.repo.get_artifact(self.paper["version_id"], "pdf").error_type, "SizeLimit")
                self.assertFalse(list(self.root.glob("raw/pdf/*.tmp")))

    def test_disallowed_sources_and_redirects(self):
        allowed = self.paper["pdf_url"]
        for bad in (
            "http://arxiv.org/pdf/2410.12551v1", "https://arxiv.org.evil.org/pdf/2410.12551v1",
            "https://localhost/pdf/2410.12551v1", "https://arxiv.org/pdf/2410.12551v2",
            "https://other@arxiv.org/pdf/2410.12551v1", "https://arxiv.org:8443/pdf/2410.12551v1",
        ):
            with self.subTest(url=bad):
                self.paper["pdf_url"] = bad
                self.assertEqual(self.run_download(lambda _: self.fail("Unsafe request"))["failed"], 1)
        self.paper["pdf_url"] = allowed
        self.assertEqual(self.run_download(lambda _: httpx.Response(
            302, headers={"Location": "//127.0.0.1/pdf/2410.12551v1"},
        ))["failed"], 1)
        self.assertEqual(self.calls, [allowed])

    def test_non_transient_failure_does_not_block_other_papers(self):
        self.repo.ingest(write_input(self.root, [record("2408.13687v1")]), self.run_id)
        responses = iter([httpx.Response(404), httpx.Response(200, content=self.body)])
        reports = download_papers(self.repo, self.root, self.run_id, list(self.repo.versions()),
                                  client=self.client(lambda _: next(responses)), config=self.config)
        self.assertEqual((reports["success"], reports["failed"]), (1, 1))
