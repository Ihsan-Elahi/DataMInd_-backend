import smtplib
import unittest
from unittest.mock import call, patch

from fastapi import HTTPException

import main


class SMTPEmailTests(unittest.TestCase):
    def send_with_mocked_smtp(self, purpose):
        configuration = {
            "SMTP_HOST": "sandbox.smtp.mailtrap.io",
            "SMTP_PORT": 2525,
            "SMTP_USER": "mailtrap-user-sentinel",
            "SMTP_PASSWORD": "mailtrap-password-sentinel",
            "SMTP_FROM": "DataMind <noreply@example.com>",
        }
        with patch.multiple(main, **configuration), patch(
            "main.smtplib.SMTP"
        ) as smtp_constructor:
            smtp = smtp_constructor.return_value.__enter__.return_value
            main.send_otp_email(
                "recipient@example.test",
                "otp-sentinel-123456",
                purpose=purpose,
            )

        smtp_constructor.assert_called_once_with(
            "sandbox.smtp.mailtrap.io", 2525, timeout=20
        )
        smtp.ehlo.assert_has_calls([call(), call()])
        smtp.starttls.assert_called_once_with()
        smtp.login.assert_called_once_with(
            "mailtrap-user-sentinel", "mailtrap-password-sentinel"
        )
        message = smtp.send_message.call_args.args[0]
        self.assertEqual(message["To"], "recipient@example.test")
        self.assertEqual(message["From"], "DataMind <noreply@example.com>")
        return message.get_content()

    def test_registration_email_uses_configured_smtp(self):
        content = self.send_with_mocked_smtp("registration")
        self.assertIn("verify your email address", content)
        self.assertIn("This code expires in", content)

    def test_password_reset_email_preserves_reset_copy(self):
        content = self.send_with_mocked_smtp("password_reset")
        self.assertIn("Reset your DataMind password", content)
        self.assertIn("ignore this email", content)

    def test_smtp_failure_returns_generic_error_and_logs_no_secrets(self):
        configuration = {
            "SMTP_HOST": "sandbox.smtp.mailtrap.io",
            "SMTP_PORT": 2525,
            "SMTP_USER": "mailtrap-user-sentinel",
            "SMTP_PASSWORD": "mailtrap-password-sentinel",
            "SMTP_FROM": "DataMind <noreply@example.com>",
        }
        with patch.multiple(main, **configuration), patch(
            "main.smtplib.SMTP"
        ) as smtp_constructor:
            smtp = smtp_constructor.return_value.__enter__.return_value
            smtp.login.side_effect = smtplib.SMTPAuthenticationError(
                535, b"private server response"
            )
            with self.assertLogs("ai_dataset_platform", level="ERROR") as logs:
                with self.assertRaises(HTTPException) as raised:
                    main.send_otp_email(
                        "recipient@example.test",
                        "otp-sentinel-123456",
                        purpose="registration",
                    )

        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(
            raised.exception.detail,
            "Could not send the verification email. Please try again.",
        )
        logged = "\n".join(logs.output)
        for secret in (
            "mailtrap-password-sentinel",
            "otp-sentinel-123456",
            "private server response",
            "recipient@example.test",
        ):
            self.assertNotIn(secret, logged)


if __name__ == "__main__":
    unittest.main()
