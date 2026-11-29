import requests
import time

# Wait a moment for server to be ready
time.sleep(3)

r = requests.get("http://localhost:8538", timeout=15)
print("Status:", r.status_code)
print("OK" if r.status_code == 200 else "FAIL")
print("Body length:", len(r.text))