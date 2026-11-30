
import os
import smtplib
from email.message import EmailMessage
from dotenv import load_dotenv

load_dotenv()

SMTP_HOST = os.getenv("SMTP_HOST")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD")
SMTP_FROM = os.getenv("SMTP_FROM")

msg = EmailMessage()
msg["Subject"] = "DataMind OTP Testing"
msg["From"] = SMTP_FROM
msg["To"] = "test@example.com"
msg.set_content("""
Welcome to DataMind!

This is a test email.
Your Mailtrap SMTP connection is working.
""")

try:
    with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as server:
        server.ehlo()
        server.starttls()
        server.ehlo()
        server.login(SMTP_USER, SMTP_PASSWORD)
        server.send_message(msg)

    print("SUCCESS: Test email sent to Mailtrap!")

except Exception as e:
    print("ERROR:", str(e))
