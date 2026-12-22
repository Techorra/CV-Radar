"""End-to-end tests: the real agent and OpenRouter client against a local fake server."""

import csv
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image
from reportlab.pdfgen import canvas

from cv_radar import agent, cli
from cv_radar.agent import Screener, VisionNotSupportedError, write_csv
from cv_radar.key_rotator import FailoverRunner, KeyRotator
from cv_radar.schemas import CandidateEvaluation
from cv_radar.tools import InputError, ad_image_data_url, find_ad_image, list_cvs, read_cv_text

K1, K2, K3 = (f"sk-or-v1-{c * 24}{n}" for c, n in (("a", "1111"), ("b", "2222"), ("c", "3333")))


def evaluation(name="a.pdf", **changes):
    values = {
        "pdf_filename": name,
        "candidate_name": "Test Person",
        "email": f"{name}@example.com",
        "location": "Rawalpindi",
        "is_near_target_location": True,
        "match_score": 90,
        "fit_tier": "Perfect Match",
        "reason": "Matches the ad.",
    }
    return values | changes


def make_pdf(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(path))
    for index, line in enumerate(text.splitlines()):
        pdf.drawString(50, 800 - 15 * index, line)
    pdf.save()


def make_cv(path, name):
    make_pdf(path, f"{name}\nPython developer with five years of experience\nRawalpindi, Pakistan")


class FakeOpenRouter:
    """Answers like a model: transcribes the ad, calls tools, then returns evaluations."""

    def __init__(self):
        self.calls = []
        self.failures = {}  # key -> (status, message)
        self.overrides = {}  # filename -> evaluation changes
        self.omit_in_batches = set()
        self.ad_text = "Python developer\nTARGET_LOCATION: Islamabad"
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                key = self.headers["authorization"].removeprefix("Bearer ")
                fake.calls.append((key, body))
                status, payload = fake.reply(key, body)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/api/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def reply(self, key, body):
        if key in self.failures:
            status, message = self.failures[key]
            return status, {"error": {"code": status, "message": message}}
        messages = body["messages"]
        if not body.get("tools"):
            return 200, self.completion(content=self.ad_text)
        tool_results = [m for m in messages if m["role"] == "tool"]
        if not tool_results:
            return 200, self.completion(
                calls=[("read_hiring_ad", {}), ("list_cv_files", {})]
            )
        prompt = next(m["content"] for m in messages if m["role"] == "user")
        text = prompt if isinstance(prompt, str) else prompt[0]["text"]
        names = re.findall(r"^.+\.pdf$", text, flags=re.M)
        if len(tool_results) == 2:
            return 200, self.completion(calls=[("read_cv", {"filename": n}) for n in names])
        if len(names) > 1:
            names = [n for n in names if n not in self.omit_in_batches]
        items = [evaluation(n, **self.overrides.get(n, {})) for n in names]
        return 200, self.completion(calls=[("BatchReport", {"evaluations": items})])

    @staticmethod
    def completion(content=None, calls=()):
        message = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = [
                {
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
                for i, (name, args) in enumerate(calls)
            ]
        return {
            "id": "x",
            "object": "chat.completion",
            "created": 1,
            "model": "fake",
            "system_fingerprint": None,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if calls else "stop",
                    "logprobs": None,
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }


@pytest.fixture
def api(monkeypatch):
    fake = FakeOpenRouter()
    monkeypatch.setenv("OPENROUTER_API_BASE", fake.url)
    agent.create_chat_model.cache_clear()
    yield fake
    agent.create_chat_model.cache_clear()
    fake.server.shutdown()
    fake.server.server_close()


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "ad").mkdir()
    (tmp_path / "CVs").mkdir()
    Image.new("RGB", (40, 40), "white").save(tmp_path / "ad" / "job.png")
    return tmp_path


def make_screener(root, models=("test/model:free",), **kwargs):
    runner = FailoverRunner(KeyRotator([K1, K2, K3]), models, sleep=lambda _: None)
    options = {
        "cv_dir": root / "CVs",
        "ad_dir": root / "ad",
        "output_json": root / "outputs" / "all.json",
        "output_csv": root / "outputs" / "perfect.csv",
        "modalities": dict,
        "target_location": "Islamabad or Rawalpindi",
    }
    return Screener(runner, **(options | kwargs))


def read_csv(root):
    with open(root / "outputs" / "perfect.csv", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


# --- Shortlist rules ---


def test_csv_keeps_only_perfect_fit_near_the_target(tmp_path):
    rows = [
        evaluation("good.pdf", match_score=80, fit_tier="Strong Match"),
        evaluation("best.pdf", match_score=95),
        # The model claims these are perfect; the rules disagree.
        evaluation("far.pdf", location="Karachi", is_near_target_location=False,
                   is_perfect_candidate=True),
        evaluation("no_location.pdf", location=None, is_perfect_candidate=True),
        evaluation("weak.pdf", match_score=30, fit_tier="Weak Match", is_perfect_candidate=True),
        evaluation("low_score.pdf", match_score=60, is_perfect_candidate=True),
    ]
    path = tmp_path / "out.csv"
    assert write_csv(path, [CandidateEvaluation(**row) for row in rows]) == 2
    with open(path, encoding="utf-8-sig", newline="") as file:
        assert [r["pdf_filename"] for r in csv.DictReader(file)] == ["best.pdf", "good.pdf"]


def test_csv_has_one_row_per_person_and_no_formulas(tmp_path):
    rows = [
        evaluation("old.pdf", email=None, phone="0300-1234567", match_score=80),
        evaluation("new.pdf", email=None, phone="+92-300-1234567", match_score=90,
                   candidate_name="=HYPERLINK(1)"),
    ]
    path = tmp_path / "out.csv"
    assert write_csv(path, [CandidateEvaluation(**row) for row in rows]) == 1
    text = path.read_text(encoding="utf-8-sig")
    assert "new.pdf" in text and "'=HYPERLINK" in text and "+92 300 1234567" in text


def test_empty_shortlist_still_has_a_header(tmp_path):
    assert write_csv(tmp_path / "out.csv", []) == 0
    assert (tmp_path / "out.csv").read_text(encoding="utf-8-sig").startswith("pdf_filename,")


# --- Full runs ---


def test_full_run_survives_two_failing_keys(workspace, api):
    make_cv(workspace / "CVs" / "one.pdf", "Person One")
    make_cv(workspace / "CVs" / "sub" / "two.PDF", "Person Two")
    (workspace / "CVs" / "sub" / "two.PDF").rename(workspace / "CVs" / "sub" / "two.pdf")
    api.overrides["sub/two.pdf"] = {"location": "Lahore", "is_near_target_location": False}
    api.failures = {K1: (429, "Rate limit exceeded"), K2: (503, "Unavailable")}

    summary = make_screener(workspace).run()

    assert (summary.total, summary.evaluated, summary.shortlisted) == (2, 2, 1)
    assert [key for key, _ in api.calls[:3]] == [K1, K2, K3]
    assert [r["pdf_filename"] for r in read_csv(workspace)] == ["one.pdf"]
    saved = (workspace / "outputs" / "all.json").read_text(encoding="utf-8")
    assert len(json.loads(saved)["records"]) == 2
    assert not any(key in saved for key in (K1, K2, K3))


def test_rerun_skips_finished_and_renamed_cvs(workspace, api):
    make_cv(workspace / "CVs" / "one.pdf", "Person One")
    make_screener(workspace).run()
    api.calls.clear()
    (workspace / "CVs" / "one.pdf").rename(workspace / "CVs" / "renamed.pdf")

    summary = make_screener(workspace).run()

    assert summary.reused == 1 and not api.calls
    assert [r["pdf_filename"] for r in read_csv(workspace)] == ["renamed.pdf"]


def test_stops_cleanly_when_keys_run_out_then_resumes(workspace, api):
    for name in ("a", "b"):
        make_cv(workspace / "CVs" / f"{name}.pdf", f"Person {name}")
    screener = make_screener(workspace, batch_size=1)
    evaluate = screener._evaluate

    def evaluate_then_fail(*args):
        result = evaluate(*args)
        api.failures = {key: (402, "Insufficient credits") for key in (K1, K2, K3)}
        return result

    screener._evaluate = evaluate_then_fail
    summary = screener.run()
    assert summary.evaluated == 1 and summary.stopped_reason
    assert len(read_csv(workspace)) == 1

    api.failures = {}
    summary = make_screener(workspace).run()
    assert (summary.reused, summary.evaluated, summary.shortlisted) == (1, 1, 2)


def test_cv_missing_from_batch_answer_is_retried(workspace, api):
    for name in ("a", "b"):
        make_cv(workspace / "CVs" / f"{name}.pdf", f"Person {name}")
    api.omit_in_batches = {"b.pdf"}
    summary = make_screener(workspace).run()
    assert summary.evaluated == 2 and not summary.failed


def test_unreadable_and_duplicate_cvs_use_no_requests(workspace, api):
    make_cv(workspace / "CVs" / "a.pdf", "Person A")
    (workspace / "CVs" / "copy.pdf").write_bytes((workspace / "CVs" / "a.pdf").read_bytes())
    make_pdf(workspace / "CVs" / "scan.pdf", "")
    (workspace / "CVs" / "broken.pdf").write_bytes(b"not a pdf")
    summary = make_screener(workspace).run()
    assert summary.duplicates == 1
    assert set(summary.unreadable) == {"scan.pdf", "broken.pdf"}
    assert len(api.calls) == 4  # tools, ad transcription, CVs, answer


def test_changed_ad_starts_fresh_and_keeps_old_results(workspace, api):
    make_cv(workspace / "CVs" / "a.pdf", "Person A")
    make_screener(workspace).run()
    Image.new("RGB", (50, 50), "red").save(workspace / "ad" / "job.png")
    assert make_screener(workspace).run().evaluated == 1
    assert len(list((workspace / "outputs").glob("all.*.json"))) == 1


def test_ad_location_is_the_default(workspace, api):
    make_cv(workspace / "CVs" / "a.pdf", "Person A")
    api.ad_text = "Python developer\n**TARGET_LOCATION:** Lahore"
    summary = make_screener(workspace, target_location="").run()
    assert (summary.target_location, summary.shortlisted) == ("Lahore", 1)
    assert "Target location: Lahore" in json.dumps(api.calls[-1][1]["messages"])

    api.calls.clear()
    assert make_screener(workspace, target_location=None).run().reused == 1
    assert not api.calls


@pytest.mark.parametrize("setting, target", [("Islamabad", "Islamabad"), ("Anywhere", None)])
def test_setting_overrides_the_ad(workspace, api, setting, target):
    make_cv(workspace / "CVs" / "a.pdf", "Person A")
    api.ad_text = "Python developer\nTARGET_LOCATION: Lahore"
    api.overrides["a.pdf"] = {"is_near_target_location": False}
    make_screener(workspace, target_location=None).run()
    api.calls.clear()

    summary = make_screener(workspace, target_location=setting).run()  # scored again
    assert (summary.evaluated, summary.target_location) == (1, target)
    assert summary.shortlisted == (0 if target else 1)
    assert len(api.calls) == 3  # the ad transcription is reused
    assert len(list((workspace / "outputs").glob("all.*.json"))) == 1


@pytest.mark.parametrize("ad_text", ["Developer\nTARGET_LOCATION: NONE", "Developer"])
def test_ad_without_a_location_accepts_anywhere(workspace, api, ad_text):
    make_cv(workspace / "CVs" / "a.pdf", "Person A")
    api.ad_text = ad_text
    api.overrides["a.pdf"] = {"is_near_target_location": False}
    summary = make_screener(workspace, target_location=None).run()
    assert (summary.target_location, summary.shortlisted) == (None, 1)


def test_unclear_answer_does_not_pass_a_required_location():
    item = CandidateEvaluation(**evaluation(is_near_target_location=None))
    assert not item.for_target("Rawalpindi").is_perfect_candidate
    assert item.for_target(None).is_perfect_candidate


def test_text_only_models_are_reported(workspace, api):
    make_cv(workspace / "CVs" / "a.pdf", "Person A")
    screener = make_screener(workspace, modalities=lambda: {"test/model:free": ["text"]})
    with pytest.raises(VisionNotSupportedError, match="test/model:free"):
        screener.run()


def test_prompt_and_schema_exclude_gender():
    assert "gender" not in CandidateEvaluation.model_fields
    assert "Do not infer, consider or mention gender" in agent.SYSTEM_PROMPT


def test_cli_run(workspace, api, monkeypatch, capsys):
    make_cv(workspace / "CVs" / "a.pdf", "Person A")
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(agent.Screener.__init__, "__kwdefaults__",
                        agent.Screener.__init__.__kwdefaults__ | {"modalities": dict})
    assert cli.main(["--api-keys", f"{K1},{K2},{K3}", "--model", "test/model:free", "--location", "Rawalpindi"]) == 0
    output = capsys.readouterr()
    assert "Shortlisted: 1" in output.out
    assert K1 not in output.out + output.err
    assert (workspace / "outputs" / "perfect_candidates.csv").exists()


# --- File tools ---


def test_newest_ad_is_used_unless_specified(tmp_path):
    for age, name in enumerate(("new.webp", "old.bmp")):
        Image.new("RGB", (10, 10)).save(tmp_path / name)
        os.utime(tmp_path / name, (1000 - age, 1000 - age))
    (tmp_path / "notes.txt").write_text("ignored")
    assert find_ad_image(tmp_path).name == "new.webp"
    assert find_ad_image(tmp_path, tmp_path / "old.bmp").name == "old.bmp"
    assert ad_image_data_url(tmp_path / "old.bmp").startswith("data:image/jpeg;base64,")
    with pytest.raises(InputError):
        find_ad_image(tmp_path / "missing")


def test_path_traversal_is_refused(tmp_path):
    make_cv(tmp_path / "secret.pdf", "Secret")
    cvs = tmp_path / "CVs"
    make_cv(cvs / "ok.pdf", "Fine")
    assert list_cvs(cvs) == ["ok.pdf"]
    assert "Fine" in read_cv_text(cvs, "ok.pdf")
    for name in ("../secret.pdf", str(tmp_path / "secret.pdf")):
        with pytest.raises(InputError, match="outside"):
            read_cv_text(cvs, name)
