"""
Email Service
Sends transactional email (e.g. password reset) via SMTP.

Pluggable by design: if SMTP credentials are not configured (SMTP_USER /
SMTP_PASSWORD blank), the service does NOT fail — it logs the message/link so the
flow still works in development/demo. Drop real SMTP creds into .env and it sends
real mail with no code changes.
"""
import smtplib
import ssl
import logging
from email.message import EmailMessage
from typing import Optional

from app.core.config import settings

logger = logging.getLogger(__name__)


def is_configured() -> bool:
    """True when SMTP credentials are present and real mail can be sent."""
    return bool(settings.SMTP_USER and settings.SMTP_PASSWORD)


def send_email(to_email: str, subject: str, html_body: str, text_body: Optional[str] = None) -> bool:
    """
    Send an email. Returns True if actually sent via SMTP, False if it fell back
    to logging (unconfigured) or failed.
    """
    if not is_configured():
        logger.warning(
            "SMTP not configured (SMTP_USER/SMTP_PASSWORD blank). "
            "Email to %s NOT sent. Subject: %s", to_email, subject
        )
        if text_body:
            logger.warning("Email body (fallback log):\n%s", text_body)
        return False

    from_addr = settings.SMTP_FROM or settings.SMTP_USER
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = f"{settings.SMTP_FROM_NAME} <{from_addr}>"
    msg["To"] = to_email
    msg.set_content(text_body or "Please view this email in an HTML-capable client.")
    msg.add_alternative(html_body, subtype="html")

    try:
        context = ssl.create_default_context()
        with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT, timeout=20) as server:
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
            server.login(settings.SMTP_USER, settings.SMTP_PASSWORD)
            server.send_message(msg)
        logger.info("Email sent to %s (subject: %s)", to_email, subject)
        return True
    except Exception as e:
        logger.error("Failed to send email to %s: %s", to_email, e)
        return False


def send_password_reset_email(to_email: str, reset_link: str, expire_minutes: int) -> bool:
    """Send the password-reset email containing the tokenized reset link."""
    subject = "Reset your MyAria-i password"
    text_body = (
        f"We received a request to reset your MyAria-i password.\n\n"
        f"Click the link below to set a new password. "
        f"This link expires in {expire_minutes} minutes and can only be used once:\n\n"
        f"{reset_link}\n\n"
        f"If you didn't request this, you can safely ignore this email."
    )
    html_body = f"""\
<div style="font-family:Arial,Helvetica,sans-serif;max-width:520px;margin:0 auto;color:#1f2937">
  <h2 style="color:#6d28d9;margin-bottom:8px">Reset your password</h2>
  <p>We received a request to reset your <strong>MyAria-i</strong> password.</p>
  <p>Click the button below to set a new password. This link expires in
     <strong>{expire_minutes} minutes</strong> and can only be used once.</p>
  <p style="text-align:center;margin:28px 0">
    <a href="{reset_link}"
       style="background:#6d28d9;color:#fff;text-decoration:none;padding:12px 28px;
              border-radius:8px;display:inline-block;font-weight:bold">Reset password</a>
  </p>
  <p style="font-size:13px;color:#6b7280">
    Or paste this link into your browser:<br>
    <a href="{reset_link}" style="color:#6d28d9;word-break:break-all">{reset_link}</a>
  </p>
  <hr style="border:none;border-top:1px solid #e5e7eb;margin:24px 0">
  <p style="font-size:12px;color:#9ca3af">
    If you didn't request a password reset, you can safely ignore this email.
  </p>
</div>"""
    return send_email(to_email, subject, html_body, text_body)
