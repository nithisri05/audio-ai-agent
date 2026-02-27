# Voice AI Agent  
### FastAPI + Whisper + GPT Tool Calling + TTS

A production-ready **Voice AI Assistant API** built using FastAPI and OpenAI.

This system accepts voice input, removes silence using VAD, converts speech to text, intelligently decides whether to use tools (calculator, password generator, date), generates a response using GPT, and returns both text and AI-generated speech.

---

## Features

- Voice Input API Endpoint
- Silence Removal using Silero VAD
- Speech-to-Text (Whisper)
- GPT-4.1-nano with Function Calling
- Built-in Tools:
  - Mathematical Calculator
  - Secure Password Generator
  - Current Date Fetcher
- Text-to-Speech (gpt-4o-mini-tts)
- Conversation Memory Handling
- FastAPI Backend
- Auto Audio File Hosting

---

## System Architecture

```
User Voice Input
        ↓
Save Raw Audio
        ↓
FFmpeg Conversion (webm → wav)
        ↓
Silero VAD (Remove Silence)
        ↓
Whisper Transcription
        ↓
GPT-4.1-nano (Tool Calling Enabled)
        ↓
Execute Tool (if required)
        ↓
Generate Final Response
        ↓
Text-to-Speech Conversion
        ↓
Return JSON (Transcript + Response + Audio URL)
```

---

## Tech Stack

- Python
- FastAPI
- OpenAI API
- Whisper (Speech-to-Text)
- GPT-4.1-nano
- GPT-4o-mini-tts
- Silero VAD (PyTorch)
- FFmpeg
- NumPy
- Torch

---

## Project Structure

```
voice-ai-agent/
│
├── main.py
├── .env
├── requirements.txt
└── README.md
```

---

## Environment Variables

Create a `.env` file in the root directory:

```
OPENAI_API_KEY=your_openai_api_key
OPENAI_BASE_URL=https://api.openai.com/v1
```

---

## Installation

### 1️.Clone the Repository

```bash
git clone https://github.com/yourusername/voice-ai-agent.git
cd voice-ai-agent
```

### 2️.Create Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate         # Windows
```

### 3️.Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️.Install FFmpeg

Make sure FFmpeg is installed and accessible in PATH.

Check with:

```bash
ffmpeg -version
```

---

## Run the Server

```bash
uvicorn main:app --reload
```

Server will start at:

```
http://127.0.0.1:8000
```

---

## API Endpoint

### POST `/voice`

Accepts:
- Audio file (webm format recommended)

Returns:

```json
{
  "transcript": "User spoken text",
  "response": "AI generated response",
  "audio_url": "http://127.0.0.1:8000/audio/output_xxx.mp3"
}
```

---

## Available AI Tools

### 1️.Calculator
Performs safe mathematical operations.

Example:
```
"Calculate 25 * 4"
```

---

### 2️.Password Generator
Generates secure passwords.

Example:
```
"Generate a password of length 12"
```

---

### 3️.Current Date
Returns today's date.

Example:
```
"What is today's date?"
```

---

## How Tool Calling Works

- GPT automatically decides when a tool is required.
- Tool is executed in backend.
- Result is appended to conversation memory.
- Final response is generated using updated memory.

---

## Security Notes

- Mathematical expressions are parsed safely using `ast`.
- Tools are restricted to predefined functions.
- No arbitrary code execution.

---

## Requirements

- Python 3.9+
- FFmpeg installed
- OpenAI API Key
- Internet connection

---

## Future Improvements

- Persistent database memory
- Frontend UI
- Streaming responses
- WebSocket support
- Docker deployment
- Multi-user session handling

---

