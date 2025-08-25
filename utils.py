import os
import cv2
import time
from dotenv import load_dotenv
import requests

# ---------------------------
# Load environment variables
# ---------------------------
load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# ---------------------------
# Save detections with timestamp
# ---------------------------
def log_detection(name_with_confidence):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] {name_with_confidence}\n"

    with open("detections.log", "a") as log_file:
        log_file.write(log_entry)

    print(f"📝 Logged detection: {log_entry.strip()}")

# ---------------------------
# Send Telegram notification
# ---------------------------
def send_notification(name_with_confidence, frame):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("⚠️ Telegram credentials missing. Skipping notification.")
        return

    try:
        # Send text message
        text_url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        message = f"🚨 Detected: {name_with_confidence}"
        text_resp = requests.post(text_url, data={"chat_id": TELEGRAM_CHAT_ID, "text": message})
        text_result = text_resp.json()

        if not text_result.get("ok"):
            print(f"⚠️ Failed to send text message: {text_result}")
            return

        # Save frame to send as image
        img_path = "alert.jpg"
        cv2.imwrite(img_path, frame)

        # Send image
        photo_url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
        with open(img_path, "rb") as photo:
            photo_resp = requests.post(photo_url, data={"chat_id": TELEGRAM_CHAT_ID}, files={"photo": photo})
        photo_result = photo_resp.json()

        if not photo_result.get("ok"):
            print(f"⚠️ Failed to send photo: {photo_result}")
            return

        print(f"📲 Notification sent successfully: {name_with_confidence}")

    except Exception as e:
        print(f"⚠️ Exception while sending Telegram notification: {e}")
