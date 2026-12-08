import json
from datetime import datetime, timezone

from logpulse.contracts import EvidenceRef
from logpulse.llm import client, gemini
from logpulse.llm.redact import redact_evidence, redact_text


def test_openstack_access_line_preserves_diagnostics():
    # OpenStack access-log format with substituted identifiers.
    raw = (
        "2017-05-14 19:39:01.445 INFO nova.osapi_compute.wsgi.server "
        "[req-12345678-1234-1234-1234-123456789abc "
        "0123456789abcdef0123456789abcdef -] 192.0.2.13 "
        '"GET /servers/12345678-1234-1234-1234-123456789abc HTTP/1.1" '
        "status: 200 len: 1583 time: 0.1919448"
    )
    safe = redact_text(raw)
    assert safe == (
        "2017-05-14 19:39:01.445 INFO nova.osapi_compute.wsgi.server "
        '[<REQ> <ID> -] <IP> "GET /servers/<UUID> HTTP/1.1" status: 200 len: 1583 time: 0.1919448'
    )
    assert redact_text(safe) == safe


def test_secrets_and_bgl_hex():
    text = (
        'Authorization: Bearer sample.token password="two words" '
        "jwt=eyJabc.eyJdef.signature aws=AKIA0123456789ABCDEF "
        "address=0x0123456789abcdef0123456789abcdef0123456789abcdef"
    )
    assert redact_text(text) == (
        'Authorization: Bearer <SECRET> password="<SECRET>" '
        "jwt=<SECRET> aws=<SECRET> "
        "address=0x0123456789abcdef0123456789abcdef0123456789abcdef"
    )
    assert json.loads(redact_text('{"password": "two words"}')) == {"password": "<SECRET>"}


def test_redact_evidence_preserves_citations_and_bounds():
    raw = EvidenceRef(event_id="openstack:normal1:1", timestamp=datetime.now(timezone.utc),
                      component="nova-api", template_id="openstack_T1", level="INFO",
                      snippet="peer 1.2.3.4 " + "password=x " * 19)
    [safe] = redact_evidence([raw])
    assert safe.event_id == raw.event_id
    assert "1.2.3.4" in raw.snippet
    assert safe.snippet.startswith("peer <IP> password=<SECRET>")
    assert len(safe.snippet) == 240
    EvidenceRef.model_validate(safe.model_dump())


def test_shared_llm_entry_points_redact_outgoing_text(monkeypatch):
    class MockClient:
        def complete(self, prompt, system_instruction=None, json_mode=False):
            assert prompt == "peer <IP>"
            assert system_instruction.startswith("password=<SECRET>")
            return gemini.LLMResponse('{"rationale": "ok"}')

    from pydantic import create_model

    answer = create_model("Answer", rationale=(str, ...))
    monkeypatch.setattr(client, "get_llm_client", MockClient)
    assert client.complete_text("peer 192.0.2.1", "password=example")
    assert client.complete_json("peer 192.0.2.1", answer, "password=example").rationale == "ok"
