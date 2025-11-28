import requests

url = "https://localhost.scode.web.id/2025-rezky-absensi-facereconigtion/"

response = requests.get(url)

print("Status Code:", response.status_code)
print("URL Final setelah redirect:", response.url)

print("\n=== Response Text ===")
print(response.text)
