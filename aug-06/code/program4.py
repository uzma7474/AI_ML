# communicate with ollama models using REST APIs

# used to send the REST API requests
import requests
import json

# ollama is providing the REST APIs on port 11434
base_url = "http://localhost:11434/api/generate"

# create the body (data)
data = {
    "model": "llama3.1:8b",
    "messages": [
        {"role": "user", "content": "what is the color of sky?"}
    ],
    "stream": False
}

# send the request to the ollama
response = requests.post(

    # url to send the request
    base_url, 

    # send the body in json format
    data=json.dumps(data), 

    # send the content type 
    headers={"Content-type": "application/json"}
)

# process the response
print(response.json())
