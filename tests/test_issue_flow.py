import json

import pytest

from config.settings import settings
from core.flows import issue_flow as F


# ---------------------------------------------------------------- fixtures

class FakeWA:
    def __init__(self):
        self.texts, self.buttons, self.flows = [], [], []

    def send_message(self, user_id, message=None, media=None):
        self.texts.append((user_id, message))
        return {"ok": True}

    def send_buttons(self, user_id, body, buttons):
        self.buttons.append((user_id, body, buttons))
        return {"ok": True}

    def send_flow(self, user_id, **kw):
        self.flows.append((user_id, kw))
        return {"ok": True}


@pytest.fixture
def mem_dir(tmp_path, monkeypatch):
    from core.memory import memory_service
    orig = memory_service.ConversationMemory.__init__
    monkeypatch.setattr(
        memory_service.ConversationMemory, "__init__",
        lambda self, base_dir=None: orig(self, base_dir=str(tmp_path)),
    )
    monkeypatch.setattr(settings, "ENABLE_VECTOR_MEMORY", False)
    return tmp_path


@pytest.fixture
def tickets(monkeypatch):
    created = []

    def fake_create(phone, issue, summary="", status="Open"):
        created.append({"phone": phone, "issue": issue, "summary": summary})
        return f"TKT-{len(created)}"

    monkeypatch.setattr("core.tickets.ticket_manager.create_ticket", fake_create)
    return created


def nfm(token, **answers):
    return {
        "type": "interactive",
        "interactive": {
            "type": "nfm_reply",
            "nfm_reply": {"name": "flow", "body": "Sent",
                          "response_json": json.dumps({"flow_token": token, **answers})},
        },
    }


def button(bid, title="x"):
    return {"type": "interactive", "interactive": {"type": "button_reply", "button_reply": {"id": bid, "title": title}}}


# ---------------------------------------------------------------- Flow JSON validity

@pytest.mark.parametrize("lang", ["bn", "en"])
def test_flow_json_respects_meta_limits(lang):
    fj = F.build_flow_json(lang)
    assert fj["version"] == "7.3"
    screen = fj["screens"][0]
    assert screen["id"] == F.SCREEN_ID and screen["terminal"] is True
    kids = {c["type"]: c for c in screen["layout"]["children"]}

    assert len(kids["RadioButtonsGroup"]["label"]) <= 30
    assert all(len(o["title"]) <= 30 for o in kids["RadioButtonsGroup"]["data-source"])
    assert len(kids["Dropdown"]["label"]) <= 20
    assert all(len(o["title"]) <= 30 for o in kids["Dropdown"]["data-source"])
    assert len(kids["TextInput"]["label"]) <= 20
    assert len(kids["TextArea"]["label"]) <= 20
    assert len(kids["Footer"]["label"]) <= 35
    assert kids["Footer"]["on-click-action"]["name"] == "complete"

    # Flow JSON ≥ 6.0 rejects empty strings anywhere
    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            assert o.strip(), "empty string in Flow JSON"
    walk(fj)


@pytest.mark.parametrize("lang", ["bn", "en"])
def test_button_titles_and_cta_fit(lang):
    t = F.TEXT[lang]
    assert len(t["btn_yes"]) <= 20 and len(t["btn_no"]) <= 20
    assert len(t["invite_cta"]) <= 30


def test_every_fix_has_both_languages_and_matches_a_problem():
    ids = {p for p, _ in F.PROBLEMS}
    for pid, by_lang in F.FIXES.items():
        assert pid in ids
        assert set(by_lang) == {"bn", "en"}


# ---------------------------------------------------------------- behaviour

def test_known_problem_gets_instant_fix_then_not_solved_opens_ticket(mem_dir, tickets):
    wa = FakeWA()
    flow = F.IssueFlow(wa)

    assert flow.handle_incoming(
        nfm("bdissue:bn:abc123", app="spice", problem="login", facility="Savar UHC", details=""), "+8801"
    )
    # instant KB fix in Bangla with two buttons, no ticket yet
    user, body, btns = wa.buttons[0]
    assert "Forgot Password" in body and "প্রথমে" in body
    assert [b[0] for b in btns] == ["flowfix:yes:abc123", "flowfix:no:abc123"]
    assert tickets == []

    assert flow.handle_incoming(button("flowfix:no:abc123"), "+8801")
    assert len(tickets) == 1
    t = tickets[0]
    assert t["phone"] == "+8801"
    assert "[SPICE]" in t["issue"] and "Can't log in" in t["issue"] and "Savar UHC" in t["issue"]
    assert "Not solved" in t["summary"]
    assert "TKT-1" in wa.texts[-1][1]

    # double tap / redelivery does not open a second ticket
    flow.handle_incoming(button("flowfix:no:abc123"), "+8801")
    assert len(tickets) == 1


def test_solved_closes_without_ticket(mem_dir, tickets):
    wa = FakeWA()
    flow = F.IssueFlow(wa)
    flow.handle_incoming(nfm("bdissue:en:r1", app="comemr", problem="sync", facility="X"), "+8802")
    flow.handle_incoming(button("flowfix:yes:r1"), "+8802")
    assert tickets == []
    assert "glad" in wa.texts[-1][1]


def test_problem_without_self_fix_opens_ticket_immediately(mem_dir, tickets):
    wa = FakeWA()
    F.IssueFlow(wa).handle_incoming(
        nfm("bdissue:en:r2", app="spice", problem="crash", facility="Y", details="closes on start"), "+8803"
    )
    assert wa.buttons == []
    assert len(tickets) == 1 and "closes on start" in tickets[0]["issue"]


class StubComposer:
    def __init__(self, answer, meta):
        self.result = (answer, meta)
        self.calls = []

    def answer(self, query, language=None, session_id=None):
        self.calls.append((query, language))
        return self.result


def test_other_with_confident_ai_answer_offers_buttons(mem_dir, tickets):
    wa = FakeWA()
    comp = StubComposer("Go to Settings and update the app.", {"confidence": 0.9})
    F.IssueFlow(wa, composer_getter=lambda: comp).handle_incoming(
        nfm("bdissue:bn:r3", app="spice", problem="other", facility="Z", details="অ্যাপ আপডেট হচ্ছে না"), "+8804"
    )
    assert comp.calls == [("অ্যাপ আপডেট হচ্ছে না", "bn")]
    assert "update the app" in wa.buttons[0][1]
    assert tickets == []


def test_other_with_unconfident_ai_opens_ticket(mem_dir, tickets):
    wa = FakeWA()
    comp = StubComposer("Not sure.", {"confidence": 0.1, "low_confidence": True})
    F.IssueFlow(wa, composer_getter=lambda: comp).handle_incoming(
        nfm("bdissue:en:r4", app="spice", problem="other", facility="Z", details="weird printer issue"), "+8805"
    )
    assert wa.buttons == []
    assert len(tickets) == 1 and "AI could not answer" in tickets[0]["summary"]


def test_unresolved_form_placeholder_treated_as_empty(mem_dir, tickets):
    wa = FakeWA()
    F.IssueFlow(wa).handle_incoming(
        nfm("bdissue:en:r5", app="spice", problem="other", facility="Z", details="${form.details}"), "+8806"
    )
    assert len(tickets) == 1 and "Details: -" in tickets[0]["issue"]


def test_foreign_flows_and_plain_buttons_are_left_alone(mem_dir, tickets):
    flow = F.IssueFlow(FakeWA())
    assert flow.handle_incoming(nfm("someone_else_token", a=1), "+1") is False
    assert flow.handle_incoming(button("menu_1"), "+1") is False
    assert flow.handle_incoming({"type": "text", "text": {"body": "hi"}}, "+1") is False


def test_expired_not_solved_resends_form(mem_dir, tickets, monkeypatch):
    monkeypatch.setattr(settings, "ISSUE_FLOW_ID_BN", "111")
    monkeypatch.setattr(settings, "ISSUE_FLOW_DEFAULT_LANGUAGE", "bn")
    wa = FakeWA()
    F.IssueFlow(wa).handle_incoming(button("flowfix:no:unknownref"), "+8807")
    assert tickets == []
    assert wa.flows and wa.flows[0][1]["flow_id"] == "111"


# ---------------------------------------------------------------- triggers & wiring

def test_trigger_words():
    assert F.is_trigger("Report")
    assert F.is_trigger("সমস্যা")
    assert F.is_trigger("ticket!")
    assert not F.is_trigger("how do I report a sync problem")


def test_send_form_payload(monkeypatch):
    import httpx
    from core.whatsapp.whatsapp_service import WhatsAppService

    monkeypatch.setattr(settings, "ISSUE_FLOW_ID_EN", "999")
    monkeypatch.setattr(settings, "ISSUE_FLOW_ID_BN", "")
    monkeypatch.setattr(settings, "ISSUE_FLOW_MODE", "draft")
    sent = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        sent["json"] = json
        return httpx.Response(200, json={"messages": [{"id": "m"}]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    # bn requested but only en configured -> falls back to en
    assert F.IssueFlow(WhatsAppService("p", "t")).send_form("+1", "bn") is True
    params = sent["json"]["interactive"]["action"]["parameters"]
    assert sent["json"]["interactive"]["type"] == "flow"
    assert params["flow_message_version"] == "3"
    assert params["flow_id"] == "999"
    assert params["flow_token"].startswith("bdissue:en:")
    assert params["flow_action_payload"] == {"screen": "REPORT_ISSUE"}
    assert params["mode"] == "draft"


def test_menu_option_1_and_keyword_send_form(mem_dir, monkeypatch):
    from rag.flow import BotFlow

    monkeypatch.setattr(settings, "ENABLE_CONVERSATION_MEMORY", True)
    monkeypatch.setattr(settings, "ISSUE_FLOW_ID_BN", "111")
    monkeypatch.setattr(settings, "ISSUE_FLOW_ID_EN", "222")

    wa = FakeWA()
    bot = BotFlow(None, None, wa, composer=object())
    bot.issue_flow = F.IssueFlow(wa)

    bot.handle_message("+8809", "আমার অ্যাপে সমস্যা হচ্ছে", session_id="+8809")  # first touch -> menu
    out, meta = bot.handle_message("+8809", "1", session_id="+8809")
    assert meta.get("issue_form_sent")
    assert wa.flows[-1][1]["flow_id"] == "111"  # Bangla, from earlier Bangla message

    out, meta = bot.handle_message("+8809", "report", session_id="+8809")
    assert meta.get("issue_form_sent")
    assert wa.flows[-1][1]["flow_id"] == "222"  # typed English -> English form


def test_webhook_routes_form_submission_to_issue_flow(monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_module

    handled = []
    monkeypatch.setattr(app_module.issue_flow, "handle_incoming", lambda msg, frm: handled.append(frm) or True)
    monkeypatch.setattr(app_module.whatsapp_service, "mark_read_and_typing", lambda mid: True)

    class Bot:
        def handle_message(self, **kw):
            raise AssertionError("form submissions must not reach the chat bot")

    app_module.app.state.bot = Bot()
    payload = {"entry": [{"changes": [{"value": {"messages": [
        {"from": "+8801", "id": "wamid.FORM1", **nfm("bdissue:bn:z")}
    ]}}]}]}
    r = TestClient(app_module.app).post("/whatsapp/webhook", json=payload)
    assert r.status_code == 200
    assert handled == ["+8801"]
