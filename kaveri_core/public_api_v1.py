"""Kaveri AI — Clean Public Delivery API v1 (REST Chat, Zero-Branding Web Widget, WhatsApp Cloud Webhook).

Every delivery channel routes through the exact same verified pipeline:
  Indian DPDP PII Scrub -> Approved Q&A Override -> Hybrid RRF Retrieval -> Refusal-First Citations -> Call Log.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import pathlib
import re
import time
import uuid
from typing import Any

import visitor
import requests
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

import workspace_router as ws_router
import workspace_store as store

router = APIRouter(prefix="/api/v1", tags=["public-v1"])
public_router = APIRouter(prefix="/api/public", tags=["public-forms"])

_EMAIL_RE = re.compile(r"^[^@\s<>]+@[^@\s<>]+\.[^@\s<>]{2,}$")
_ALLOWED_CONTACT_CATS = {"support", "data_deletion", "privacy_access", "grievance", "beta", "security"}


class PublicContactIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(min_length=3, max_length=200)
    category: str = Field(default="support", max_length=40)
    message: str = Field(min_length=10, max_length=3000)
    consent: bool = False


class SampleQuestionIn(BaseModel):
    message: str = Field(min_length=1, max_length=300)


_SAMPLE_NAME = "Sample price list.csv"
_SAMPLE_FILE = b"""Treatment,Price,Duration
Consultation,Rs 300,15 minutes
Teeth cleaning,Rs 800,30 minutes
Tooth filling,Rs 1200,45 minutes
Root canal,Rs 4500,90 minutes
"""


@public_router.post("/sample-answer")
def public_sample_answer(req: SampleQuestionIn):
    """Home page demo: the real answer engine reading a small sample file. Nothing is stored."""
    text, _ = ws_router._extract(_SAMPLE_NAME, _SAMPLE_FILE)
    passages = [{"n": i + 1, "text": t} for i, t in enumerate(ws_router._chunk_text(text))]
    found = ws_router._extractive_grounded_answer(req.message, passages)
    return {"ok": True, "refused": found["refused"], "reply": found["reply"],
            "source": "" if found["refused"] else _SAMPLE_NAME}


class PublicUnsubscribeIn(BaseModel):
    email: str = Field(min_length=3, max_length=200)
    reason: str = Field(default="", max_length=500)


@public_router.post("/contact")
def public_contact_submit(req: PublicContactIn):
    """Public contact, grievance, and DPDP data-deletion request intake (consent required)."""
    name = req.name.strip()
    email = req.email.strip().lower()
    cat = req.category.strip().lower()
    msg = req.message.strip()
    if "<" in name or ">" in name:
        raise HTTPException(status_code=422, detail="Name cannot contain HTML angle brackets.")
    if not _EMAIL_RE.match(email):
        raise HTTPException(status_code=422, detail="Please enter a valid email address.")
    if cat not in _ALLOWED_CONTACT_CATS:
        raise HTTPException(status_code=422, detail="Invalid request category.")
    if not req.consent:
        raise HTTPException(status_code=422, detail="Explicit 18+ consent is required to submit this request.")
    if len(msg) < 10:
        raise HTTPException(status_code=422, detail="Please provide at least 10 characters of detail.")

    ticket_id = f"KAV-REQ-{uuid.uuid4().hex[:8].upper()}"
    clean_msg, _, _ = ws_router._scrub_text(msg)
    store.add_feedback(email, f"contact:{cat}", f"[{ticket_id}] {name}: {clean_msg}", "/contact")

    sink_dir = (os.environ.get("KAVERI_EMAIL_SINK_DIR") or "").strip()
    if sink_dir:
        out_dir = pathlib.Path(sink_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"contact_{ticket_id}.json").write_text(
            json.dumps(
                {
                    "ticket_id": ticket_id,
                    "name": name,
                    "email": email,
                    "category": cat,
                    "message": clean_msg,
                    "consent": True,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        resend_key = (os.environ.get("RESEND_API_KEY") or "").strip()
        if resend_key:
            from_addr = (os.environ.get("EMAIL_FROM") or "Kaveri AI Studio <noreply@kaveriai.in>").strip()
            try:
                requests.post(
                    "https://api.resend.com/emails",
                    headers={"Authorization": f"Bearer {resend_key}", "Content-Type": "application/json"},
                    json={
                        "from": from_addr,
                        "to": ["support@kaveriai.in"],
                        "reply_to": email,
                        "subject": f"[{ticket_id}] {cat} request from {name}",
                        "text": f"Ticket: {ticket_id}\nCategory: {cat}\nFrom: {name} <{email}>\n\n{clean_msg}",
                    },
                    timeout=8,
                )
            except Exception:
                pass

    return {"ok": True, "ticket_id": ticket_id, "category": cat, "sla_days": 7}


@public_router.post("/unsubscribe")
def public_unsubscribe(req: PublicUnsubscribeIn):
    """Record email update opt-out without disclosing whether an account exists."""
    email = req.email.strip().lower()
    if not _EMAIL_RE.match(email):
        raise HTTPException(status_code=422, detail="Please enter a valid email address.")
    reason = req.reason.strip()[:500]
    store.add_feedback(email, "email_unsubscribe", reason or "User opted out via /unsubscribe", "/unsubscribe")
    sink_dir = (os.environ.get("KAVERI_EMAIL_SINK_DIR") or "").strip()
    if sink_dir:
        out_dir = pathlib.Path(sink_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"unsub_{uuid.uuid4().hex[:8]}.json").write_text(
            json.dumps({"email": email, "reason": reason, "status": "unsubscribed"}, indent=2),
            encoding="utf-8",
        )
    return {"ok": True, "status": "unsubscribed"}

from urllib.parse import urlparse








_WIDGET_CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type, X-API-Key, Authorization",
    "Access-Control-Allow-Methods": "POST, OPTIONS",
}


class PublicChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    app_id: str = Field(default="", max_length=120)


def _extract_api_key(request: Request) -> str:
    key = (request.headers.get("x-api-key") or "").strip()
    if key:
        return key
    auth = (request.headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth.split(" ", 1)[1].strip()
    return ""


def _check_allowed_origin(request: Request, d: dict[str, Any]) -> None:
    """Enforce optional per-deployment allowed_origins host whitelist to stop key theft."""
    raw = str(d.get("allowed_origins") or "").strip()
    if not raw:
        return
    allowed = {
        h.strip().lower().removeprefix("https://").removeprefix("http://").split("/", 1)[0].split(":", 1)[0]
        for h in raw.split(",")
        if h.strip()
    }
    if not allowed or "*" in allowed:
        return
    origin_hdr = (request.headers.get("origin") or request.headers.get("referer") or "").strip()
    if not origin_hdr:
        return  # Allow server-to-server curl/backend calls with no browser Origin/Referer
    host = origin_hdr.lower().removeprefix("https://").removeprefix("http://").split("/", 1)[0].split(":", 1)[0]
    req_host = (getattr(getattr(request, "url", None), "hostname", "") or "").lower()
    site_hosts = {(urlparse(u.strip()).hostname or "").lower() for u in (os.environ.get("KAVERI_FRONTEND_URL") or "").split(",")}
    if host and (host == req_host or host in site_hosts):
        return  # Always allow the preview on Kaveri's own website
    if host not in allowed and not any(host.endswith("." + a) for a in allowed):
        raise HTTPException(status_code=403, detail=f"Origin '{host}' is not permitted for this API key.")


def _resolve_deploy(request: Request, explicit_app_id: str = "") -> dict[str, Any]:
    api_key = _extract_api_key(request)
    if not api_key:
        raise HTTPException(status_code=401, detail="Missing API key. Pass X-API-Key or Authorization: Bearer <key>.")
    d = store.get_deploy_by_key(api_key)
    if not d:
        raise HTTPException(status_code=401, detail="Invalid API key.")
    if explicit_app_id and d["id"] != explicit_app_id:
        raise HTTPException(status_code=401, detail="API key does not match this app_id.")
    _check_allowed_origin(request, d)
    return d


def _run_assistant_pipeline(d: dict[str, Any], message: str) -> dict[str, Any]:
    owner = d["owner"]
    app_id = d["id"]
    a = store.get_assistant(owner, d["assistant_id"])
    if not a:
        raise HTTPException(status_code=404, detail="The assistant behind this application no longer exists.")
    t0 = time.time()
    clean_msg, _, pii_redacted = ws_router._scrub_text(message)
    model = a.get("model") or ws_router._answer_model(owner, a.get("kb_id") or "")
    system = ws_router._assistant_system(a)
    citations: list[dict[str, Any]] = []
    override_hit = False
    refused = False
    err = ""
    answer = ""
    try:
        if a.get("kb_id"):
            g = ws_router._grounded(owner, clean_msg, a["kb_id"], model, instructions=system)
            if g.get("refused"):
                answer = g.get("refusal_message") or ws_router.REFUSAL_TEXT
                refused = True
            else:
                answer = g.get("answer") or ""
                err = g.get("error") or ""
                citations = g.get("citations") or []
                override_hit = bool(g.get("override_hit"))
        else:
            res = ws_router._chat(owner, model, [{"role": "user", "content": clean_msg}], system=system, max_tokens=700)
            answer, err = res["reply"], res["error"]
    except Exception as exc:  # noqa: BLE001
        answer, err = "", type(exc).__name__
    ms = int((time.time() - t0) * 1000)
    store.log_app_call(app_id, owner, clean_msg, answer or err, ms, bool(answer))
    return {
        "ok": bool(answer),
        "app_id": app_id,
        "reply": answer,
        "error": err,
        "citations": citations,
        "override_hit": override_hit,
        "refused": refused,
        "pii_redacted": pii_redacted,
        "model": model,
        "latency_ms": ms,
    }


@router.options("/chat", include_in_schema=False)
def public_chat_options():
    return Response(status_code=204, headers=_WIDGET_CORS)


@router.post("/chat")
def public_chat(req: PublicChatIn, request: Request):
    """Public API v1 chat endpoint authenticated by app X-API-Key or Bearer token."""
    d = _resolve_deploy(request, req.app_id.strip())
    allowed, used, limit, warn = store.check_and_increment_quota(d["owner"])
    quota_hdrs = {
        **_WIDGET_CORS,
        "X-Kaveri-Quota-Used": str(used),
        "X-Kaveri-Quota-Limit": str(limit),
    }
    if warn:
        quota_hdrs["X-Kaveri-Quota-Warning"] = warn
    if not allowed:
        return JSONResponse(
            {
                "ok": False,
                "detail": f"Monthly query quota reached ({used}/{limit}). Upgrade plan or add a top-up pack.",
                "app_id": d["id"],
                "quota": {"used": used, "limit": limit, "warning": "100_pct"},
            },
            status_code=429,
            headers=quota_hdrs,
        )
    result = _run_assistant_pipeline(d, req.message)
    if not result["ok"]:
        return JSONResponse(
            {"ok": False, "detail": result["error"] or "The assistant could not answer.", "app_id": d["id"]},
            status_code=502,
            headers=quota_hdrs,
        )
    return JSONResponse(
        {
            "ok": True,
            "app_id": result["app_id"],
            "reply": result["reply"],
            "citations": result["citations"],
            "override_hit": result["override_hit"],
            "refused": result["refused"],
            "pii_redacted": result["pii_redacted"],
            "model": result["model"],
            "latency_ms": result["latency_ms"],
            "quota": {"used": used, "limit": limit, "warning": warn},
        },
        headers=quota_hdrs,
    )


_WIDGET_JS = r"""(function () {
  "use strict";
  var script = document.currentScript;
  if (!script) return;
  var appId = script.getAttribute("data-app") || "";
  var apiKey = script.getAttribute("data-key") || "";
  var title = script.getAttribute("data-title") || "Assistant";
  var accent = script.getAttribute("data-color") || "#6739CE";
  if (!/^#[0-9a-f]{6}$/i.test(accent)) accent = "#6739CE";
  var welcome = script.getAttribute("data-welcome") || "Hello. Ask me a question.";
  var starters = (script.getAttribute("data-questions") || "").split("|").map(function (q) { return q.trim(); }).filter(Boolean).slice(0, 4);
  var person = (script.getAttribute("data-whatsapp") || "").replace(/\D/g, "");
  var scriptSrc = script.getAttribute("src") || "";
  var derivedBase = "";
  try {
    derivedBase = new URL(scriptSrc, window.location.href).origin;
  } catch (_) {
    derivedBase = window.location.origin;
  }
  var apiBase = (script.getAttribute("data-api-base") || derivedBase).replace(/\/+$/, "");
  if (!appId || !apiKey) return;
  if (document.getElementById("kaveri-widget-root")) return;

  var style = document.createElement("style");
  style.textContent = [
    "#kaveri-widget-root{position:fixed;right:20px;bottom:20px;z-index:2147483000;font:16px/24px 'DM Sans',system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:#10211B}",
    "#kaveri-widget-root *{box-sizing:border-box}",
    "#kaveri-widget-btn{display:grid;place-items:center;padding:0;margin-left:auto;width:56px;height:56px;border-radius:999px;border:none;cursor:pointer;color:#fff;box-shadow:0 8px 24px rgba(16,33,27,.28);background:" + accent + "}",
    "#kaveri-widget-root svg{width:24px;height:24px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;vertical-align:middle}",
    "#kaveri-widget-box{display:none;flex-direction:column;width:380px;max-width:calc(100vw - 32px);height:560px;max-height:calc(100vh - 110px);margin-bottom:12px;border-radius:16px;overflow:hidden;background:#fff;border:1px solid #D6DFDA;box-shadow:0 18px 48px rgba(16,33,27,.22)}",
    "#kaveri-widget-box.open{display:flex}",
    "#kaveri-widget-head{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:10px 8px 10px 16px;background:" + accent + ";color:#fff;font-weight:700}",
    "#kaveri-widget-head small{display:block;font-size:12px;line-height:16px;font-weight:500}",
    "#kaveri-widget-close{background:transparent;border:none;color:#fff;font-size:26px;width:44px;height:44px;cursor:pointer;line-height:1}",
    "#kaveri-widget-log{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:12px}",
    ".kw-msg{padding:10px 14px;border-radius:14px;white-space:pre-wrap;overflow-wrap:anywhere}",
    ".kw-user{align-self:flex-end;max-width:86%;background:" + accent + ";color:#fff}",
    ".kw-bot{background:#F1F5F2;color:#10211B}",
    ".kw-cite{display:block;width:100%;margin-top:8px;padding:10px 12px;min-height:44px;text-align:left;font:500 14px/20px inherit;font-family:inherit;border-radius:10px;background:#FFF2C9;color:#10211B;border:0;cursor:pointer}",
    ".kw-start{display:block;width:fit-content;max-width:100%;margin-top:8px;padding:10px 14px;min-height:44px;text-align:left;font:inherit;border-radius:10px;background:#fff;color:#10211B;border:1px solid #87988F;cursor:pointer;text-decoration:none}",
    ".kw-snippet{padding:0 12px 10px;margin-top:-4px;font-size:14px;line-height:20px;border-radius:0 0 10px 10px;background:#FFF2C9;color:#10211B}",
    ".kw-badge{display:inline-block;margin-top:8px;font-size:12px;line-height:16px;font-weight:600;padding:4px 10px;border-radius:999px;background:#E0EEE7;color:#08402D}",
    "#kaveri-widget-form{display:flex;gap:6px;margin:0 12px;padding:4px;border:1px solid #87988F;border-radius:12px;background:#fff}",
    "#kaveri-widget-form:focus-within{outline:2px solid " + accent + "}",
    "#kaveri-widget-input{flex:1;min-width:0;padding:8px 10px;border:0;outline:0;background:none;color:#10211B;font:inherit}",
    "#kaveri-widget-send{display:grid;place-items:center;padding:0;width:44px;height:40px;border-radius:10px;border:none;background:" + accent + ";color:#fff;cursor:pointer}",
    "#kaveri-widget-send:disabled{opacity:.5}",
    "#kaveri-widget-note{margin:8px 12px 10px;text-align:center;font-size:12px;line-height:16px;color:#4B5C55}",
    "@media (max-width:480px){#kaveri-widget-root:has(.open){inset:0}#kaveri-widget-box{width:100%;max-width:none;height:100%;max-height:none;margin:0;border:0;border-radius:0}#kaveri-widget-box.open+#kaveri-widget-btn{display:none}}",
    "@media (prefers-reduced-motion:reduce){#kaveri-widget-root *{transition:none!important;animation:none!important}}"
  ].join("");
  document.head.appendChild(style);

  function icon(d) {
    var ns = "http://www.w3.org/2000/svg";
    var svg = document.createElementNS(ns, "svg");
    var path = document.createElementNS(ns, "path");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    path.setAttribute("d", d);
    svg.appendChild(path);
    return svg;
  }

  var root = document.createElement("div");
  root.id = "kaveri-widget-root";

  var box = document.createElement("div");
  box.id = "kaveri-widget-box";
  box.setAttribute("role", "dialog");
  box.setAttribute("aria-label", title);

  var head = document.createElement("div");
  head.id = "kaveri-widget-head";
  var titleEl = document.createElement("span");
  titleEl.textContent = title;
  var sub = document.createElement("small");
  sub.textContent = "Answers from our documents";
  titleEl.appendChild(sub);
  var closeBtn = document.createElement("button");
  closeBtn.id = "kaveri-widget-close";
  closeBtn.type = "button";
  closeBtn.setAttribute("aria-label", "Close chat");
  closeBtn.appendChild(icon("M6 6l12 12M18 6L6 18"));
  head.appendChild(titleEl);
  head.appendChild(closeBtn);

  var log = document.createElement("div");
  log.id = "kaveri-widget-log";
  log.setAttribute("aria-live", "polite");

  var form = document.createElement("form");
  form.id = "kaveri-widget-form";
  var input = document.createElement("input");
  input.id = "kaveri-widget-input";
  input.type = "text";
  input.placeholder = "Type your question";
  input.maxLength = 1000;
  input.setAttribute("aria-label", "Your question");
  var sendBtn = document.createElement("button");
  sendBtn.id = "kaveri-widget-send";
  sendBtn.type = "submit";
  sendBtn.setAttribute("aria-label", "Send");
  sendBtn.appendChild(icon("M21 3L10 14M21 3l-7 18-4-7-7-4z"));
  form.appendChild(input);
  form.appendChild(sendBtn);

  box.appendChild(head);
  box.appendChild(log);
  box.appendChild(form);
  var foot = document.createElement("div");
  foot.id = "kaveri-widget-note";
  foot.textContent = "AI answers can be wrong. Do not share private details.";
  box.appendChild(foot);

  var btn = document.createElement("button");
  btn.id = "kaveri-widget-btn";
  btn.type = "button";
  btn.setAttribute("aria-label", "Open " + title);
  btn.appendChild(icon("M4 4h16v13H8l-4 4z"));

  root.appendChild(box);
  root.appendChild(btn);
  document.body.appendChild(root);

  function addMessage(role, text, meta) {
    var msg = document.createElement("div");
    msg.className = "kw-msg " + (role === "user" ? "kw-user" : "kw-bot");
    msg.textContent = role === "user" ? text : String(text).replace(/\s*\[\d+\]/g, "");
    if (meta && meta.override_hit) {
      var br = document.createElement("div");
      var badge = document.createElement("span");
      badge.className = "kw-badge";
      badge.textContent = "Answer written by our team";
      br.appendChild(badge);
      msg.appendChild(br);
    }
    if (meta && !meta.override_hit && Array.isArray(meta.citations)) {
      meta.citations.forEach(function (c) {
        var chip = document.createElement("button");
        chip.type = "button";
        chip.className = "kw-cite";
        chip.textContent = "From: " + (c.doc || "Source");
        chip.setAttribute("aria-expanded", "false");
        var snippetEl = document.createElement("div");
        snippetEl.className = "kw-snippet";
        snippetEl.style.display = "none";
        snippetEl.textContent = c.quote || "";
        chip.addEventListener("click", function () {
          var show = snippetEl.style.display === "none";
          snippetEl.style.display = show ? "block" : "none";
          chip.setAttribute("aria-expanded", String(show));
        });
        msg.appendChild(chip);
        msg.appendChild(snippetEl);
      });
    }
    log.appendChild(msg);
    log.scrollTop = log.scrollHeight;
  }

  addMessage("bot", welcome);
  if (starters.length) {
    var starterBox = document.createElement("div");
    starters.forEach(function (q) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "kw-start";
      b.textContent = q;
      b.addEventListener("click", function () { if (!sendBtn.disabled) ask(q); });
      starterBox.appendChild(b);
    });
    log.appendChild(starterBox);
  }
  btn.addEventListener("click", function () {
    box.classList.toggle("open");
    if (box.classList.contains("open")) input.focus();
  });
  closeBtn.addEventListener("click", function () {
    box.classList.remove("open");
  });
  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") box.classList.remove("open");
  });

  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    var q = (input.value || "").trim();
    if (!q) return;
    input.value = "";
    ask(q);
  });

  // When there is no answer, a visitor can carry on with a real person on WhatsApp.
  function offerPerson(q) {
    if (person.length < 8 || person.length > 15) return;
    var a = document.createElement("a");
    a.className = "kw-start";
    a.href = "https://wa.me/" + person + "?text=" + encodeURIComponent(q);
    a.target = "_blank";
    a.rel = "noopener";
    a.textContent = "Ask a person on WhatsApp";
    log.appendChild(a);
    log.scrollTop = log.scrollHeight;
  }

  function ask(q) {
    sendBtn.disabled = true;
    addMessage("user", q);
    fetch(apiBase + "/api/v1/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-API-Key": apiKey },
      body: JSON.stringify({ app_id: appId, message: q })
    })
      .then(function (res) { return res.json().then(function (d) { return { ok: res.ok, d: d }; }); })
      .then(function (out) {
        if (!out.ok || !out.d.ok) {
          addMessage("bot", (out.d && out.d.detail) || "Unable to answer right now.");
          return;
        }
        addMessage("bot", out.d.refused ? "I do not have that information. Please contact us directly." : out.d.reply || "", out.d);
        if (out.d.refused) offerPerson(q);
      })
      .catch(function () {
        addMessage("bot", "Network error. Please try again.");
      })
      .finally(function () {
        sendBtn.disabled = false;
      });
  }
})();
"""


@router.get("/widget.js")
def public_widget_js():
    """Zero-branding 1-line embeddable website chat widget."""
    return Response(
        content=_WIDGET_JS,
        media_type="application/javascript; charset=utf-8",
        headers={"Cache-Control": "public, max-age=300", "Access-Control-Allow-Origin": "*"},
    )


@router.get("/webhooks/whatsapp/{app_id}")
def whatsapp_webhook_verify(
    app_id: str,
    hub_mode: str = Query(default="", alias="hub.mode"),
    hub_verify_token: str = Query(default="", alias="hub.verify_token"),
    hub_challenge: str = Query(default="", alias="hub.challenge"),
):
    """Meta WhatsApp Business Cloud webhook verification handshake (fails closed)."""
    configured = (os.environ.get("KAVERI_WHATSAPP_VERIFY_TOKEN") or "").strip()
    if not configured:
        raise HTTPException(status_code=503, detail="WhatsApp webhook verify token is not configured on this server.")
    if hub_mode != "subscribe" or not hmac.compare_digest(hub_verify_token or "", configured):
        raise HTTPException(status_code=403, detail="Webhook verification failed.")
    return PlainTextResponse(hub_challenge, status_code=200)


def _send_whatsapp_text(recipient: str, body_text: str) -> bool:
    token = (os.environ.get("KAVERI_WHATSAPP_ACCESS_TOKEN") or "").strip()
    phone_id = (os.environ.get("KAVERI_WHATSAPP_PHONE_NUMBER_ID") or "").strip()
    if not token or not phone_id or not recipient:
        return False
    try:
        r = requests.post(
            f"https://graph.facebook.com/v21.0/{phone_id}/messages",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={
                "messaging_product": "whatsapp",
                "to": recipient,
                "type": "text",
                "text": {"body": body_text[:4000]},
            },
            timeout=10,
        )
        return r.status_code in (200, 201)
    except requests.RequestException:
        return False


@router.post("/webhooks/whatsapp/{app_id}")
async def whatsapp_webhook_receive(app_id: str, request: Request):
    """Meta WhatsApp Business Cloud incoming message handler with strict HMAC-SHA256 verification."""
    app_secret = (os.environ.get("KAVERI_WHATSAPP_APP_SECRET") or "").strip()
    if not app_secret:
        raise HTTPException(status_code=503, detail="WhatsApp webhook secret is not configured on this server.")
    raw_body = await request.body()
    sig_header = (request.headers.get("x-hub-signature-256") or "").strip()
    expected = "sha256=" + hmac.new(app_secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    if not sig_header or not hmac.compare_digest(sig_header, expected):
        raise HTTPException(status_code=401, detail="Invalid X-Hub-Signature-256 webhook signature.")
    d = store.get_deploy_by_id(app_id)
    if not d:
        raise HTTPException(status_code=404, detail="Deployment not found.")
    try:
        payload = json.loads(raw_body.decode("utf-8") or "{}")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid JSON webhook payload.")

    replies: list[dict[str, Any]] = []
    entries = payload.get("entry") if isinstance(payload, dict) else []
    for entry in entries or []:
        for change in entry.get("changes") or []:
            value = change.get("value") or {}
            for msg in value.get("messages") or []:
                if (msg.get("type") or "") != "text":
                    continue
                sender = str(msg.get("from") or "").strip()
                text_body = str((msg.get("text") or {}).get("body") or "").strip()
                if not text_body:
                    continue
                allowed, _used, _limit, _warn = store.check_and_increment_quota(d["owner"])
                if not allowed:
                    replies.append({"from": sender, "reply": "", "quota_reached": True, "outbound_sent": False})
                    continue
                res = _run_assistant_pipeline(d, text_body)
                reply_text = res["reply"] or ws_router.REFUSAL_TEXT
                sent = _send_whatsapp_text(sender, reply_text)
                replies.append({
                    "from": sender,
                    "reply": reply_text,
                    "override_hit": res["override_hit"],
                    "refused": res["refused"],
                    "citations": res["citations"],
                    "outbound_sent": sent,
                })
    return {"ok": True, "app_id": app_id, "handled": len(replies), "replies": replies}


@router.get("/openapi.json", include_in_schema=False)
def public_v1_openapi_spec():
    """Curated public OpenAPI 3.1.0 spec for Kaveri AI Public API v1 and health/contact endpoints."""
    spec: dict[str, Any] = {
        "openapi": "3.1.0",
        "info": {
            "title": "Kaveri AI Public API",
            "version": "1.0.0",
            "summary": "Private DPDP PII-scrubbed Document AI REST API, Web Widget, and Health Endpoints",
            "description": (
                "Official REST API for Kaveri AI (kaveriai.in) by Kaveri AI Tech (MSME UDYAM-AP-24-0070682, India). "
                "Query private PDF, Excel, Word, and CSV knowledge bases with citation-backed refusal-first answers, "
                "embed the zero-watermark website widget, or submit public contact/grievance requests."
            ),
            "contact": {"name": "Kaveri AI Support", "email": "support@kaveriai.in", "url": "https://kaveriai.in/contact"},
        },
        "servers": [{"url": "https://kaveriai.in", "description": "Production"}],
        "components": {
            "securitySchemes": {
                "ApiKeyAuth": {
                    "type": "apiKey",
                    "in": "header",
                    "name": "X-API-Key",
                    "description": "Workspace deployment API key prefixed with kv_ (generated self-serve inside /workspace).",
                },
                "BearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                    "bearerFormat": "JWT",
                    "description": "Authenticated user JWT session token.",
                },
            },
            "schemas": {
                "StructuredError": {
                    "type": "object",
                    "required": ["ok", "code", "detail", "resolution"],
                    "properties": {
                        "ok": {"type": "boolean", "const": False},
                        "code": {"type": "string", "example": "NOT_FOUND"},
                        "detail": {"type": "string", "example": "Resource not found."},
                        "resolution": {"type": "string", "example": "See https://kaveriai.in/docs or https://kaveriai.in/api/v1/openapi.json"},
                    },
                },
                "HealthResponse": {
                    "type": "object",
                    "required": ["ok", "status", "service", "version"],
                    "properties": {
                        "ok": {"type": "boolean", "example": True},
                        "status": {"type": "string", "example": "ok"},
                        "service": {"type": "string", "example": "kaveri-enduser-studio"},
                        "version": {"type": "string", "example": "3.0.0"},
                    },
                },
                "ChatRequest": {
                    "type": "object",
                    "required": ["app_id", "message"],
                    "properties": {
                        "app_id": {"type": "string", "description": "Deployment identifier from Deploy & Usage."},
                        "message": {"type": "string", "minLength": 1, "maxLength": 4000, "description": "End-user question."},
                    },
                },
                "ChatResponse": {
                    "type": "object",
                    "required": ["ok", "app_id", "reply", "refused", "citations"],
                    "properties": {
                        "ok": {"type": "boolean"},
                        "app_id": {"type": "string"},
                        "reply": {"type": "string"},
                        "refused": {"type": "boolean"},
                        "override_hit": {"type": "boolean"},
                        "citations": {"type": "array", "items": {"type": "object"}},
                    },
                },
                "ContactRequest": {
                    "type": "object",
                    "required": ["name", "email", "message", "consent"],
                    "properties": {
                        "name": {"type": "string", "minLength": 1, "maxLength": 120},
                        "email": {"type": "string", "format": "email"},
                        "category": {"type": "string", "enum": sorted(_ALLOWED_CONTACT_CATS), "default": "support"},
                        "message": {"type": "string", "minLength": 10, "maxLength": 3000},
                        "consent": {"type": "boolean"},
                    },
                },
                "ContactResponse": {
                    "type": "object",
                    "properties": {
                        "ok": {"type": "boolean"},
                        "ticket_id": {"type": "string"},
                        "category": {"type": "string"},
                        "sla_days": {"type": "integer"},
                    },
                },
            },
        },
        "paths": {
            "/api/health": {
                "get": {
                    "operationId": "getApiHealth",
                    "summary": "Check API health status",
                    "description": "Unauthenticated liveness endpoint returning service status and version.",
                    "security": [],
                    "responses": {
                        "200": {
                            "description": "Service is healthy.",
                            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/HealthResponse"}}},
                        }
                    },
                }
            },
            "/api/v1/chat": {
                "post": {
                    "operationId": "postChatCompletion",
                    "summary": "Query a deployed private document assistant",
                    "description": "Runs DPDP PII scrubbing, approved Q&A override lookup, hybrid retrieval, and refusal-first citation generation.",
                    "security": [{"ApiKeyAuth": []}],
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ChatRequest"}}},
                    },
                    "responses": {
                        "200": {
                            "description": "Grounded reply or safe refusal with citations.",
                            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ChatResponse"}}},
                        },
                        "401": {"description": "Invalid or missing API key.", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/StructuredError"}}}},
                        "403": {"description": "Origin not in deployment allow-list.", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/StructuredError"}}}},
                        "429": {"description": "Monthly quota or rate limit reached.", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/StructuredError"}}}},
                    },
                }
            },
            "/api/v1/widget.js": {
                "get": {
                    "operationId": "getEmbedWidgetScript",
                    "summary": "Fetch zero-watermark embeddable chat widget JS",
                    "description": "Returns the lightweight JavaScript snippet for embedding a Kaveri AI assistant on an allowed domain.",
                    "security": [],
                    "parameters": [
                        {"name": "app_id", "in": "query", "required": True, "schema": {"type": "string"}, "description": "Deployment ID."}
                    ],
                    "responses": {
                        "200": {"description": "JavaScript widget bundle.", "content": {"application/javascript": {"schema": {"type": "string"}}}},
                        "404": {"description": "Deployment not found.", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/StructuredError"}}}},
                    },
                }
            },
            "/api/public/contact": {
                "post": {
                    "operationId": "postPublicContact",
                    "summary": "Submit support, grievance, or DPDP data-deletion request",
                    "description": "Accepts consent-verified public inquiries and returns a ticket reference.",
                    "security": [],
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ContactRequest"}}},
                    },
                    "responses": {
                        "200": {"description": "Ticket created.", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ContactResponse"}}}},
                        "422": {"description": "Validation error.", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/StructuredError"}}}},
                    },
                }
            },
        },
    }
    return JSONResponse(spec, headers={"Cache-Control": "public, max-age=3600"})
