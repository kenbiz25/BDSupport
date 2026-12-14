"""
core/flows/issue_flow.py

One-tap "Report a problem" WhatsApp Flow (in-chat form), in Bangla and English.

    user taps button → form opens instantly (hosted by Meta) → Submit
      ├─ known problem  → instant fix steps from the KB + [✅ Solved] [❌ Not solved]
      │                     └─ ❌ → ticket opened automatically from the form answers
      ├─ "something else" + details → AI answer + same buttons;
      │                                low-confidence AI answer → ticket straight away
      └─ no known fix (crash, or nothing to go on) → ticket straight away

The Flow JSON is generated from this file (build_flow_json) so the form options and
the server-side handling can never drift apart. Upload it with scripts/publish_flows.py.
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from config.settings import settings

logger = logging.getLogger(__name__)

FLOW_JSON_VERSION = "7.3"
SCREEN_ID = "REPORT_ISSUE"
TOKEN_PREFIX = "bdissue"     # flow_token = bdissue:<lang>:<ref>
BUTTON_PREFIX = "flowfix"    # button id  = flowfix:<yes|no>:<ref>
CASE_MARKER = "flowcase:"           # memory: flowcase:{json}
CLOSED_MARKER = "flowcase_closed:"  # memory: flowcase_closed:<ref>

LANGS = ("bn", "en")

APPS: List[Tuple[str, str]] = [("spice", "SPICE"), ("comemr", "ComEMR")]

# (id, {lang: title}) — titles must stay ≤ 30 chars (Meta Dropdown limit)
PROBLEMS: List[Tuple[str, Dict[str, str]]] = [
    ("login",    {"en": "Can't log in / password",  "bn": "লগইন / পাসওয়ার্ড সমস্যা"}),
    ("sync",     {"en": "Data not syncing",         "bn": "ডেটা সিঙ্ক হচ্ছে না"}),
    ("patient",  {"en": "Can't find a patient",     "bn": "রোগী খুঁজে পাচ্ছি না"}),
    ("workflow", {"en": "Missing menu or workflow", "bn": "মেনু/ওয়ার্কফ্লো দেখছি না"}),
    ("mistake",  {"en": "Entered wrong data",       "bn": "ভুল তথ্য দিয়েছি"}),
    ("crash",    {"en": "App slow or crashing",     "bn": "অ্যাপ ধীর / বন্ধ হয়ে যায়"}),
    ("other",    {"en": "Something else",           "bn": "অন্য সমস্যা"}),
]

# Fix steps taken from the KB (SPICE FAQs + reset-password guide). Problems missing
# here have no documented self-fix and go straight to a ticket.
FIXES: Dict[str, Dict[str, str]] = {
    "login": {
        "en": (
            "1. On the login screen, tap \"Forgot Password\".\n"
            "2. Enter your registered phone number or email and submit.\n"
            "3. Open the link you receive (SMS or email) and set a new password.\n"
            "4. Log in with the new password.\n\n"
            "Still locked out? Your facility SPICE focal person can also recover your account."
        ),
        "bn": (
            "১. লগইন পেজে \"Forgot Password\" চাপুন।\n"
            "২. আপনার নিবন্ধিত ফোন নম্বর বা ইমেইল দিয়ে জমা দিন।\n"
            "৩. যে লিংক পাবেন (SMS বা ইমেইলে) সেটি খুলে নতুন পাসওয়ার্ড দিন।\n"
            "৪. নতুন পাসওয়ার্ড দিয়ে লগইন করুন।\n\n"
            "তারপরও না হলে আপনার কেন্দ্রের SPICE ফোকাল পারসন অ্যাকাউন্ট ঠিক করে দিতে পারবেন।"
        ),
    },
    "sync": {
        "en": (
            "1. Turn on mobile data or connect to Wi-Fi.\n"
            "2. Open the app and keep it open while connected so it can sync.\n"
            "3. Data you entered offline stays on the phone and syncs once you are connected.\n\n"
            "Note: screening works offline; other workflows need internet."
        ),
        "bn": (
            "১. মোবাইল ডেটা চালু করুন বা Wi-Fi-তে যুক্ত হন।\n"
            "২. ইন্টারনেট থাকা অবস্থায় অ্যাপটি খোলা রাখুন, যাতে সিঙ্ক হতে পারে।\n"
            "৩. অফলাইনে দেওয়া তথ্য ফোনেই থাকে, ইন্টারনেট পেলে সিঙ্ক হয়ে যায়।\n\n"
            "মনে রাখবেন: স্ক্রিনিং অফলাইনে চলে; অন্য কাজের জন্য ইন্টারনেট লাগে।"
        ),
    },
    "patient": {
        "en": (
            "1. Check the spelling of the name.\n"
            "2. Search by phone number or program ID instead.\n"
            "3. Try any other ID the patient has.\n\n"
            "Only register a new patient if they are truly not in the system, to avoid duplicate records."
        ),
        "bn": (
            "১. নামের বানান ঠিক আছে কিনা দেখুন।\n"
            "২. ফোন নম্বর বা প্রোগ্রাম আইডি দিয়ে খুঁজুন।\n"
            "৩. রোগীর অন্য কোনো আইডি থাকলে সেটি দিয়ে চেষ্টা করুন।\n\n"
            "রোগী সত্যিই সিস্টেমে না থাকলে তবেই নতুন নিবন্ধন করুন, যাতে একই রোগীর দুটি রেকর্ড না হয়।"
        ),
    },
    "workflow": {
        "en": (
            "What you can see depends on your role. If a workflow is missing, it may not be "
            "assigned to your role, or your account setup may be incomplete.\n\n"
            "Ask your supervisor or facility SPICE focal person to check your role."
        ),
        "bn": (
            "আপনি কোন মেনু দেখবেন তা আপনার ভূমিকার (role) উপর নির্ভর করে। কোনো ওয়ার্কফ্লো না দেখলে "
            "হয়তো সেটি আপনার ভূমিকায় দেওয়া নেই, অথবা অ্যাকাউন্ট সেটআপ সম্পূর্ণ হয়নি।\n\n"
            "আপনার সুপারভাইজার বা কেন্দ্রের SPICE ফোকাল পারসনকে আপনার role যাচাই করতে বলুন।"
        ),
    },
    "mistake": {
        "en": (
            "1. Correct it straight away using the app's correction option, if available.\n"
            "2. If the mistake affects the patient's care, tell your supervisor.\n"
            "3. Record the reason for the correction."
        ),
        "bn": (
            "১. অ্যাপে সংশোধনের অপশন থাকলে এখনই ঠিক করুন।\n"
            "২. ভুলটি রোগীর চিকিৎসায় প্রভাব ফেললে সুপারভাইজারকে জানান।\n"
            "৩. সংশোধনের কারণ লিখে রাখুন।"
        ),
    },
}

TEXT: Dict[str, Dict[str, str]] = {
    "en": {
        "screen_title": "Report a problem",
        "intro": "Tell us what's wrong. It takes less than a minute.",
        "app_label": "Which app?",
        "problem_label": "Problem type",
        "facility_label": "Facility / Upazila",
        "details_label": "Details (optional)",
        "submit": "Submit",
        "invite_body": "Tap the button below to report your problem. It takes less than a minute.",
        "invite_cta": "Report problem",
        "try_this": "Try this first:\n\n{steps}\n\nDid this solve it?",
        "ai_answer": "{answer}\n\nDid this solve it?",
        "btn_yes": "✅ Solved",
        "btn_no": "❌ Not solved",
        "solved": "Great, glad it's working. Message me anytime if you need help again.",
        "ticket_ok": (
            "I've opened a support ticket for you.\nTicket ID: {ticket_id}\n"
            "Our support team will follow up with you here."
        ),
        "ticket_fail": (
            "Sorry, I couldn't open a ticket right now. Please contact your facility SPICE "
            "focal person or community@medtroniclabs.org."
        ),
        "expired": "That request has expired. Please fill in the form again:",
    },
    "bn": {
        "screen_title": "সমস্যা জানান",
        "intro": "কী সমস্যা হচ্ছে জানান। এক মিনিটও লাগবে না।",
        "app_label": "কোন অ্যাপ?",
        "problem_label": "সমস্যার ধরন",
        "facility_label": "কেন্দ্র / উপজেলা",
        "details_label": "বিস্তারিত (ঐচ্ছিক)",
        "submit": "জমা দিন",
        "invite_body": "নিচের বাটনে চাপ দিয়ে আপনার সমস্যা জানান। এক মিনিটও লাগবে না।",
        "invite_cta": "সমস্যা জানান",
        "try_this": "প্রথমে এটি চেষ্টা করুন:\n\n{steps}\n\nসমস্যার সমাধান হয়েছে?",
        "ai_answer": "{answer}\n\nসমস্যার সমাধান হয়েছে?",
        "btn_yes": "✅ সমাধান হয়েছে",
        "btn_no": "❌ সমাধান হয়নি",
        "solved": "খুব ভালো! আবার কোনো সাহায্য লাগলে যেকোনো সময় মেসেজ দিন।",
        "ticket_ok": (
            "আপনার জন্য একটি সাপোর্ট টিকিট খোলা হয়েছে।\nটিকিট নম্বর: {ticket_id}\n"
            "আমাদের সাপোর্ট টিম এখানেই আপনার সাথে যোগাযোগ করবে।"
        ),
        "ticket_fail": (
            "দুঃখিত, এই মুহূর্তে টিকিট খোলা যায়নি। আপনার কেন্দ্রের SPICE ফোকাল পারসন অথবা "
            "community@medtroniclabs.org-এ যোগাযোগ করুন।"
        ),
        "expired": "এই অনুরোধের সময় শেষ হয়ে গেছে। অনুগ্রহ করে আবার ফর্মটি পূরণ করুন:",
    },
}

# Short typed commands that open the form directly
TRIGGER_WORDS = {
    "report", "report problem", "report a problem", "report issue", "form", "ticket",
    "problem", "issue", "complaint",
    "সমস্যা", "সমস্যা জানান", "রিপোর্ট", "টিকিট", "অভিযোগ", "ফর্ম",
}


# ----------------------------------------------------------------------------
# Flow JSON
# ----------------------------------------------------------------------------

def build_flow_json(lang: str) -> Dict[str, Any]:
    """Static single-screen Flow (no data endpoint needed)."""
    t = TEXT[lang]
    return {
        "version": FLOW_JSON_VERSION,
        "screens": [
            {
                "id": SCREEN_ID,
                "title": t["screen_title"],
                "terminal": True,
                "success": True,
                "layout": {
                    "type": "SingleColumnLayout",
                    "children": [
                        {"type": "TextBody", "text": t["intro"]},
                        {
                            "type": "RadioButtonsGroup",
                            "name": "app",
                            "label": t["app_label"],
                            "required": True,
                            "data-source": [{"id": i, "title": title} for i, title in APPS],
                        },
                        {
                            "type": "Dropdown",
                            "name": "problem",
                            "label": t["problem_label"],
                            "required": True,
                            "data-source": [{"id": pid, "title": titles[lang]} for pid, titles in PROBLEMS],
                        },
                        {
                            "type": "TextInput",
                            "name": "facility",
                            "label": t["facility_label"],
                            "input-type": "text",
                            "required": True,
                        },
                        {
                            "type": "TextArea",
                            "name": "details",
                            "label": t["details_label"],
                            "required": False,
                            "max-length": 500,
                        },
                        {
                            "type": "Footer",
                            "label": t["submit"],
                            "on-click-action": {
                                "name": "complete",
                                "payload": {
                                    "app": "${form.app}",
                                    "problem": "${form.problem}",
                                    "facility": "${form.facility}",
                                    "details": "${form.details}",
                                },
                            },
                        },
                    ],
                },
            }
        ],
    }


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def _problem_title(pid: str, lang: str = "en") -> str:
    for p, titles in PROBLEMS:
        if p == pid:
            return titles[lang]
    return pid or "Unknown"


def _app_title(aid: str) -> str:
    return dict(APPS).get(aid, aid or "Unknown")


def _clean(value: Any) -> str:
    """Optional fields can come back empty, missing, or as an unresolved ${form.x}."""
    s = str(value or "").strip()
    return "" if s.startswith("${") else s


def is_trigger(text: str) -> bool:
    t = re.sub(r"[^\w\sঀ-৿]", "", (text or "").strip().lower()).strip()
    return t in TRIGGER_WORDS


def flow_id_for(lang: str) -> str:
    return (settings.ISSUE_FLOW_ID_BN if lang == "bn" else settings.ISSUE_FLOW_ID_EN) or ""


def is_configured(lang: Optional[str] = None) -> bool:
    if lang:
        return bool(flow_id_for(lang))
    return any(flow_id_for(l) for l in LANGS)


def _memory():
    from core.memory.memory_service import ConversationMemory
    return ConversationMemory()


# ----------------------------------------------------------------------------
# Handler
# ----------------------------------------------------------------------------

class IssueFlow:
    def __init__(self, whatsapp, composer_getter: Optional[Callable[[], Any]] = None):
        self.whatsapp = whatsapp
        self._composer_getter = composer_getter

    # ---- outbound -----------------------------------------------------------

    def send_form(self, to: str, lang: str) -> bool:
        """Send the form button. Falls back to the other language's flow if only one is set up."""
        if not is_configured(lang):
            lang = next((l for l in LANGS if is_configured(l)), "")
            if not lang:
                return False
        token = f"{TOKEN_PREFIX}:{lang}:{uuid.uuid4().hex[:12]}"
        t = TEXT[lang]
        res = self.whatsapp.send_flow(
            to,
            flow_id=flow_id_for(lang),
            flow_token=token,
            cta=t["invite_cta"],
            body=t["invite_body"],
            first_screen=SCREEN_ID,
            mode=settings.ISSUE_FLOW_MODE,
        )
        ok = not isinstance(res, dict) or res.get("ok", True)
        if not ok:
            logger.error("Issue form send failed | to=%s | %s", to, res)
        return bool(ok)

    # ---- inbound ------------------------------------------------------------

    def handle_incoming(self, msg: dict, from_: str) -> bool:
        """Return True if this message belonged to the issue flow and was handled."""
        interactive = msg.get("interactive") or {}
        itype = interactive.get("type")

        if itype == "nfm_reply":
            raw = (interactive.get("nfm_reply") or {}).get("response_json") or "{}"
            try:
                data = json.loads(raw) if isinstance(raw, str) else dict(raw)
            except Exception:
                logger.warning("Bad flow response_json from %s: %r", from_, raw)
                return True
            token = str(data.get("flow_token") or "")
            parts = token.split(":")
            if len(parts) != 3 or parts[0] != TOKEN_PREFIX:
                return False  # some other flow — not ours
            lang = parts[1] if parts[1] in LANGS else "en"
            self._on_submit(from_, data, lang, ref=parts[2])
            return True

        if itype == "button_reply":
            bid = str((interactive.get("button_reply") or {}).get("id") or "")
            parts = bid.split(":")
            if len(parts) == 3 and parts[0] == BUTTON_PREFIX and parts[1] in ("yes", "no"):
                self._on_button(from_, solved=(parts[1] == "yes"), ref=parts[2])
                return True

        return False

    # ---- steps --------------------------------------------------------------

    def _on_submit(self, user: str, data: dict, lang: str, ref: str) -> None:
        case = {
            "ref": ref,
            "lang": lang,
            "app": _clean(data.get("app")),
            "problem": _clean(data.get("problem")),
            "facility": _clean(data.get("facility")),
            "details": _clean(data.get("details")),
        }
        t = TEXT[lang]
        mem = _memory()
        mem.save_message(user, "user", f"[Form] {_app_title(case['app'])} | "
                         f"{_problem_title(case['problem'])} | {case['facility']} | {case['details']}")

        fix = (FIXES.get(case["problem"]) or {}).get(lang)
        if fix:
            case["tried"] = "KB quick fix"
            self._save_case(mem, user, case)
            self._send_with_buttons(user, t["try_this"].format(steps=fix), lang, ref)
            mem.save_message(user, "assistant", fix)
            return

        if case["problem"] == "other" and case["details"]:
            answer, confident = self._ai_answer(case, user)
            if answer and confident:
                case["tried"] = "AI answer"
                self._save_case(mem, user, case)
                self._send_with_buttons(user, t["ai_answer"].format(answer=answer), lang, ref)
                mem.save_message(user, "assistant", answer)
                return
            case["tried"] = "AI could not answer confidently"
        else:
            case["tried"] = "No self-fix available"

        # Nothing we can answer → open the ticket straight away
        self._save_case(mem, user, case)
        self._open_ticket(mem, user, case)

    def _on_button(self, user: str, solved: bool, ref: str) -> None:
        mem = _memory()
        case, closed = self._find_case(mem, user, ref)

        if case is None:
            lang = settings.ISSUE_FLOW_DEFAULT_LANGUAGE if settings.ISSUE_FLOW_DEFAULT_LANGUAGE in LANGS else "en"
            if not solved:
                self._send_text(user, TEXT[lang]["expired"])
                self.send_form(user, lang)
            return
        if closed:
            return  # already handled (double tap / Meta redelivery)

        lang = case.get("lang", "en")
        if solved:
            mem.save_message(user, "system", CLOSED_MARKER + ref)
            mem.save_message(user, "system", "conversation_closed")
            self._send_text(user, TEXT[lang]["solved"])
            mem.save_message(user, "assistant", TEXT[lang]["solved"])
        else:
            case["tried"] = f"{case.get('tried', '')}; user replied Not solved".strip("; ")
            self._open_ticket(mem, user, case)

    # ---- pieces -------------------------------------------------------------

    def _ai_answer(self, case: dict, user: str) -> Tuple[str, bool]:
        composer = self._composer_getter() if self._composer_getter else None
        if composer is None:
            return "", False
        try:
            answer, meta = composer.answer(query=case["details"], language=case["lang"], session_id=user)
        except Exception:
            logger.exception("AI answer failed for issue form")
            return "", False
        meta = meta or {}
        threshold = float(getattr(settings, "ANSWER_CONFIDENCE_THRESHOLD", 0.55))
        confident = (
            not meta.get("low_confidence")
            and not meta.get("guarded")
            and float(meta.get("confidence", 0.0) or 0.0) >= threshold
        )
        return (answer or "").strip(), confident

    def _open_ticket(self, mem, user: str, case: dict) -> None:
        lang = case.get("lang", "en")
        t = TEXT[lang]
        issue = (
            f"[{_app_title(case.get('app'))}] {_problem_title(case.get('problem'))}"
            f" | Facility/Upazila: {case.get('facility') or '-'}"
            f" | Details: {case.get('details') or '-'}"
        )
        summary = f"Reported via WhatsApp form ({lang}). Tried: {case.get('tried') or '-'}."
        ticket_id = None
        try:
            from core.tickets.ticket_manager import create_ticket
            ticket_id = create_ticket(user, issue, summary)
        except Exception:
            logger.exception("Ticket creation failed for issue form")

        mem.save_message(user, "system", CLOSED_MARKER + case["ref"])
        mem.save_message(user, "system", "ticket_created" if ticket_id else "ticket_failed")
        reply = t["ticket_ok"].format(ticket_id=ticket_id) if ticket_id else t["ticket_fail"]
        self._send_text(user, reply)
        mem.save_message(user, "assistant", reply)

    def _send_with_buttons(self, user: str, body: str, lang: str, ref: str) -> None:
        t = TEXT[lang]
        self.whatsapp.send_buttons(
            user,
            body,
            [(f"{BUTTON_PREFIX}:yes:{ref}", t["btn_yes"]), (f"{BUTTON_PREFIX}:no:{ref}", t["btn_no"])],
        )

    def _send_text(self, user: str, text: str) -> None:
        try:
            self.whatsapp.send_message(user, message=text)
        except Exception:
            logger.exception("Failed to send issue-flow message")

    @staticmethod
    def _save_case(mem, user: str, case: dict) -> None:
        mem.save_message(user, "system", CASE_MARKER + json.dumps(case, ensure_ascii=False))

    @staticmethod
    def _find_case(mem, user: str, ref: str) -> Tuple[Optional[dict], bool]:
        case, closed = None, False
        for m in mem.get_recent(user, limit=60):
            if m.get("role") != "system":
                continue
            text = m.get("text") or ""
            if text == CLOSED_MARKER + ref:
                closed = True
            elif text.startswith(CASE_MARKER):
                try:
                    c = json.loads(text[len(CASE_MARKER):])
                except Exception:
                    continue
                if c.get("ref") == ref:
                    case = c
        return case, closed
