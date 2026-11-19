import urllib.request
import json

url = "http://localhost:11434/api/generate"
data = {
    "model": "qwen-legal",
    "prompt": "नेपालको संविधान अनुसार मौलिक हकहरु के के हुन्?",
    "stream": False
}
req = urllib.request.Request(url, data=json.dumps(data).encode('utf-8'), headers={'Content-Type': 'application/json'})

try:
    with urllib.request.urlopen(req) as response:
        result = json.loads(response.read().decode('utf-8'))
        with open("test_output.md", "w", encoding="utf-8") as f:
            f.write("### Model Response\n")
            f.write(result.get('response', ''))
        print("Success! Response written to test_output.md")
except Exception as e:
    print(f"Error: {e}")
