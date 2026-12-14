import importlib

import httpx

from config.settings import settings


def test_typing_indicator_payload(monkeypatch):
    from core.whatsapp.whatsapp_service import WhatsAppService

    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured.update(url=url, json=json, timeout=timeout)
        return httpx.Response(200, json={"success": True}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    ok = WhatsAppService(phone_id="123", token="t").mark_read_and_typing("wamid.ABC")

    assert ok is True
    assert captured["json"] == {
        "messaging_product": "whatsapp",
        "status": "read",
        "message_id": "wamid.ABC",
        "typing_indicator": {"type": "text"},
    }
    assert captured["url"].endswith("/123/messages")


def test_typing_indicator_never_raises(monkeypatch):
    from core.whatsapp.whatsapp_service import WhatsAppService

    def boom(*a, **k):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "post", boom)
    assert WhatsAppService(phone_id="1", token="t").mark_read_and_typing("wamid.X") is False


def test_duplicate_message_ids_are_ignored():
    import app as app_module

    assert app_module._seen_before("wamid.DUP-1") is False
    assert app_module._seen_before("wamid.DUP-1") is True
    assert app_module._seen_before("wamid.DUP-2") is False
    assert app_module._seen_before(None) is False


def test_composer_uses_recent_history_without_summary_llm_call(monkeypatch, tmp_path):
    from core.memory import memory_service
    from rag.composer import RagComposer

    monkeypatch.setattr(settings, "ENABLE_CONVERSATION_MEMORY", True)
    monkeypatch.setattr(settings, "ENABLE_VECTOR_MEMORY", False)

    orig_init = memory_service.ConversationMemory.__init__
    monkeypatch.setattr(
        memory_service.ConversationMemory, "__init__",
        lambda self, base_dir=None: orig_init(self, base_dir=str(tmp_path)),
    )
    mem = memory_service.ConversationMemory()
    mem.save_message("s1", "user", "I cannot log in to ComEMR")
    mem.save_message("s1", "assistant", "Try resetting your password.")
    mem.save_message("s1", "system", "menu_shown")
    mem.save_message("s1", "user", "it still fails after the reset")

    def no_summary(*a, **k):
        raise AssertionError("summarize() must not run on the answer path")

    monkeypatch.setattr(memory_service.ConversationMemory, "summarize", no_summary)

    calls = []

    def fake_chat_complete(prompt, **kwargs):
        calls.append(prompt)
        return "Answer"

    monkeypatch.setattr("adapters.llm.openai_client.chat_complete", fake_chat_complete)

    composer = RagComposer()
    retrieved = {}

    def fake_retrieve(query, top_k=None):
        retrieved["q"] = query
        return [{"text": "Reset steps", "score": 0.9, "metadata": {}}]

    monkeypatch.setattr(composer.retriever, "retrieve", fake_retrieve)

    answer, meta = composer.answer(query="it still fails after the reset", session_id="s1")

    assert answer == "Answer"
    assert len(calls) == 1  # exactly one LLM call per message
    prompt = calls[0]
    assert "user: I cannot log in to ComEMR" in prompt
    assert "assistant: Try resetting your password." in prompt
    assert "menu_shown" not in prompt
    # current message is the question, not duplicated in the history block
    assert prompt.count("it still fails after the reset") == 1
    # retrieval sees only the user's own words
    assert retrieved["q"] == "it still fails after the reset"


def test_spellcheck_off_by_default_keeps_product_names():
    from rag.flow import BotFlow

    flow = BotFlow(None, None, None, composer=object())
    assert flow.preprocess("ComEMR sync faild") == "ComEMR sync faild"


def test_reply_is_sent_before_it_is_saved(monkeypatch, tmp_path):
    from core.memory import memory_service
    from rag.flow import BotFlow

    monkeypatch.setattr(settings, "ENABLE_FIRST_TOUCH_MENU", False)
    monkeypatch.setattr(settings, "ENABLE_CONVERSATION_MEMORY", True)
    order = []

    orig_init = memory_service.ConversationMemory.__init__
    monkeypatch.setattr(
        memory_service.ConversationMemory, "__init__",
        lambda self, base_dir=None: orig_init(self, base_dir=str(tmp_path)),
    )
    orig_save = memory_service.ConversationMemory.save_message

    def spy_save(self, session_id, role, text, ts=None):
        order.append(("save", role))
        return orig_save(self, session_id, role, text, ts)

    monkeypatch.setattr(memory_service.ConversationMemory, "save_message", spy_save)

    class WA:
        def send_message(self, user_id, message=None):
            order.append(("send", None))

    class Composer:
        def answer(self, query, language=None, session_id=None):
            return "How to sync your device", {"confidence": 0.9, "citations": []}

    BotFlow(None, None, WA(), composer=Composer()).handle_message("+1", "how do I sync my tablet", session_id="s2")

    assert order.index(("send", None)) < order.index(("save", "assistant"))
