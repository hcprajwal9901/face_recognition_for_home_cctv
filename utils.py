import cv2
import os
import time
import requests
import certifi
from dotenv import load_dotenv

# ---------------------------
# Load environment variables
# ---------------------------
load_dotenv()

# ---------------------------
# Telegram configuration
# ---------------------------
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")   # ✅ fixed to match .env
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# ✅ Debug print (safe, masked)
print(f"🔑 TELEGRAM_BOT_TOKEN loaded: {'Yes' if TOKEN else 'No'}")
print(f"💬 TELEGRAM_CHAT_ID loaded: {CHAT_ID if CHAT_ID else 'Not set'}")

if TOKEN:
    print(f"🔒 Token starts with: {TOKEN[:6]}... (masked)")

# ---------------------------
# Telegram send function
# ---------------------------
def send_notification(name, frame=None):
    """
    Sends a Telegram notification with optional image.
    """
    if not TOKEN or not CHAT_ID:
        print("⚠️ Telegram credentials not set in .env")
        return

    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    message = f"👤 Detected: {name} at {time.strftime('%Y-%m-%d %H:%M:%S')}"

    try:
        # Send text message
        requests.post(
            url,
            data={"chat_id": CHAT_ID, "text": message},
            timeout=10,
            verify=certifi.where()
        )

        # Send image if frame is provided
        if frame is not None:
            _, buffer = cv2.imencode(".jpg", frame)
            files = {"photo": ("frame.jpg", buffer.tobytes(), "image/jpeg")}
            requests.post(
                f"https://api.telegram.org/bot{TOKEN}/sendPhoto",
                data={"chat_id": CHAT_ID},
                files=files,
                timeout=10,
                verify=certifi.where()
            )

        print(f"📩 Notification sent: {name}")

    except Exception as e:
        print(f"⚠️ Exception while sending Telegram notification: {e}")

# ---------------------------
# Local logging
# ---------------------------
def log_detection(name):
    """
    Logs detections to detections.log file.
    """
    with open("detections.log", "a") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {name}\n")
    print(f"📝 Logged detection: [{time.strftime('%Y-%m-%d %H:%M:%S')}] {name}")
