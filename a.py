import requests

file_path = r"D:\SwarX\Uploads\test.wav"

files = {'file': open(file_path, 'rb')}

res = requests.post("http://127.0.0.1:8000/analyze", files=files)

print("STATUS:", res.status_code)
print("RESPONSE:")
print(res.text)