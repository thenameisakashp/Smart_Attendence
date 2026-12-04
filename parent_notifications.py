"""Optional Twilio delivery for timetable-based absence alerts."""
import base64
import json
import os
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def configured_channel():
    channel = os.environ.get("PARENT_NOTIFY_CHANNEL", "").strip().lower()
    if channel not in {"sms", "whatsapp"}:
        return ""
    if not all(os.environ.get(key) for key in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN")):
        return ""
    if channel == "sms":
        return channel if os.environ.get("TWILIO_SMS_FROM") else ""
    return channel if os.environ.get("TWILIO_WHATSAPP_FROM") and os.environ.get("TWILIO_WHATSAPP_CONTENT_SID") else ""


def send_absence_alert(channel, phone, student_name, class_code, subject_name, session_date):
    """Send one message through Twilio; WhatsApp uses an approved Content template."""
    account_sid = os.environ["TWILIO_ACCOUNT_SID"]
    auth_token = os.environ["TWILIO_AUTH_TOKEN"]
    source = os.environ["TWILIO_SMS_FROM"] if channel == "sms" else os.environ["TWILIO_WHATSAPP_FROM"]
    recipient = phone if channel == "sms" else f"whatsapp:{phone}"
    sender = source if channel == "sms" else (source if source.startswith("whatsapp:") else f"whatsapp:{source}")
    fields = {"To": recipient, "From": sender}
    if channel == "sms":
        fields["Body"] = (f"Attendance notice: {student_name} was marked absent for "
                           f"{subject_name} ({class_code}) on {session_date}.")
    else:
        fields["ContentSid"] = os.environ["TWILIO_WHATSAPP_CONTENT_SID"]
        fields["ContentVariables"] = json.dumps({
            "1": student_name, "2": class_code, "3": subject_name, "4": session_date
        })
    token = base64.b64encode(f"{account_sid}:{auth_token}".encode()).decode()
    request = Request(
        f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Messages.json",
        data=urlencode(fields).encode(),
        headers={"Authorization": f"Basic {token}", "Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urlopen(request, timeout=15) as response:
        result = json.loads(response.read().decode("utf-8"))
    return str(result.get("sid", ""))
