"""
Generate (and optionally create/publish) the one-tap issue report WhatsApp Flows.

    # 1. Just write the Flow JSON files to flows/ (safe, no network):
    python scripts/publish_flows.py

    # 2. Create both flows in your WhatsApp Business Account as DRAFTS and upload JSON:
    python scripts/publish_flows.py --create
       → prints ISSUE_FLOW_ID_BN / ISSUE_FLOW_ID_EN to put in .env
       → test on your own phone with ISSUE_FLOW_MODE=draft

    # 3. When happy, publish (cannot be edited afterwards — create a new flow for changes):
    python scripts/publish_flows.py --publish <flow_id> [<flow_id> ...]

Needs in .env: META_WHATSAPP_TOKEN, WHATSAPP_WABA_ID (WhatsApp Business Account ID,
not the phone number ID), optionally WHATSAPP_API_VERSION.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from config.settings import settings  # noqa: E402
from core.flows.issue_flow import LANGS, build_flow_json  # noqa: E402

OUT_DIR = ROOT / "flows"
FLOW_NAMES = {"bn": "bdsupport_issue_report_bn", "en": "bdsupport_issue_report_en"}


def write_files() -> dict:
    OUT_DIR.mkdir(exist_ok=True)
    paths = {}
    for lang in LANGS:
        p = OUT_DIR / f"issue_report_{lang}.json"
        p.write_text(json.dumps(build_flow_json(lang), ensure_ascii=False, indent=2), encoding="utf-8")
        paths[lang] = p
        print(f"wrote {p.relative_to(ROOT)}")
    return paths


def _base() -> str:
    return f"https://graph.facebook.com/{settings.WHATSAPP_API_VERSION}"


def _headers() -> dict:
    if not settings.META_WHATSAPP_TOKEN:
        sys.exit("META_WHATSAPP_TOKEN is not set")
    return {"Authorization": f"Bearer {settings.META_WHATSAPP_TOKEN}"}


def create(paths: dict) -> None:
    if not settings.WHATSAPP_WABA_ID:
        sys.exit("WHATSAPP_WABA_ID is not set (WhatsApp Manager → Account tools → Phone numbers → WABA ID)")
    with httpx.Client(timeout=60) as c:
        for lang, path in paths.items():
            r = c.post(
                f"{_base()}/{settings.WHATSAPP_WABA_ID}/flows",
                headers=_headers(),
                json={"name": FLOW_NAMES[lang], "categories": ["CUSTOMER_SUPPORT"]},
            )
            if r.status_code >= 400:
                sys.exit(f"[{lang}] create failed: {r.status_code} {r.text}")
            flow_id = r.json()["id"]

            r = c.post(
                f"{_base()}/{flow_id}/assets",
                headers=_headers(),
                data={"name": "flow.json", "asset_type": "FLOW_JSON"},
                files={"file": ("flow.json", path.read_bytes(), "application/json")},
            )
            if r.status_code >= 400:
                sys.exit(f"[{lang}] upload failed: {r.status_code} {r.text}")
            errors = r.json().get("validation_errors") or []
            status = "OK" if not errors else f"{len(errors)} VALIDATION ERROR(S): {json.dumps(errors, ensure_ascii=False)}"
            print(f"[{lang}] flow {flow_id} created as DRAFT | {status}")
            print(f"    ISSUE_FLOW_ID_{lang.upper()}={flow_id}")


def publish(flow_ids: list[str]) -> None:
    with httpx.Client(timeout=60) as c:
        for fid in flow_ids:
            r = c.post(f"{_base()}/{fid}/publish", headers=_headers())
            print(f"publish {fid}: {r.status_code} {r.text}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--create", action="store_true", help="create both flows as drafts in your WABA")
    ap.add_argument("--publish", nargs="+", metavar="FLOW_ID", help="publish these flow IDs")
    args = ap.parse_args()

    if args.publish:
        publish(args.publish)
    else:
        files = write_files()
        if args.create:
            create(files)
