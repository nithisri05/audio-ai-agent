import os
import uuid
import json
import ast
import operator
import random
import string
import subprocess
import numpy as np
import torch
import soundfile as sf
from datetime import datetime

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from openai import OpenAI

# ==================================================
# Load Environment Variables
# ==================================================
load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")
)

# ==================================================
# FastAPI Setup
# ==================================================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve generated audio files
app.mount("/audio", StaticFiles(directory="."), name="audio")

# ==================================================
# Load Silero VAD
# ==================================================
print("Loading Silero VAD model...")

model, utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad",
    model="silero_vad",
    trust_repo=True
)

(get_speech_timestamps,
 save_audio,
 read_audio,
 VADIterator,
 collect_chunks) = utils

print("VAD Loaded Successfully.")

# ==================================================
# Conversation Memory
# ==================================================
memory = [
    {
        "role": "system",
        "content": """
        You are a helpful voice AI assistant.
        Use tools when required.
        Available tools:
        - calculate
        - generate_password
        - get_current_date
        """
    }
]

# ==================================================
# Tools
# ==================================================

def calculate(expression):
    try:
        operators = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.Pow: operator.pow
        }

        def eval_expr(node):
            if isinstance(node, ast.Num):
                return node.n
            elif isinstance(node, ast.BinOp):
                return operators[type(node.op)](
                    eval_expr(node.left),
                    eval_expr(node.right)
                )
            else:
                raise ValueError()

        node = ast.parse(expression, mode="eval").body
        return f"The result is {eval_expr(node)}"

    except:
        return "Invalid mathematical expression."


def generate_password(length):
    try:
        length = int(length)
        chars = string.ascii_letters + string.digits + string.punctuation
        password = ''.join(random.choice(chars) for _ in range(length))
        return f"Generated password: {password}"
    except:
        return "Invalid password length."


def get_current_date():
    return f"Today's date is {datetime.now().strftime('%d %B %Y')}."


tool_functions = {
    "calculate": calculate,
    "generate_password": generate_password,
    "get_current_date": get_current_date
}

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Perform mathematical calculation",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_password",
            "description": "Generate secure password",
            "parameters": {
                "type": "object",
                "properties": {"length": {"type": "number"}},
                "required": ["length"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_date",
            "description": "Get today's date",
            "parameters": {"type": "object", "properties": {}}
        }
    }
]

# ==================================================
# Remove Silence Using VAD
# ==================================================
def remove_silence(wav_path):

    wav = read_audio(wav_path, sampling_rate=16000)
    speech_timestamps = get_speech_timestamps(
        wav,
        model,
        sampling_rate=16000
    )

    if not speech_timestamps:
        return wav_path  # No speech detected

    speech = collect_chunks(speech_timestamps, wav)

    vad_filename = f"vad_{uuid.uuid4()}.wav"
    save_audio(vad_filename, speech, sampling_rate=16000)

    return vad_filename


# ==================================================
# Voice Endpoint
# ==================================================
@app.post("/voice")
async def voice_agent(file: UploadFile = File(...)):

    # ----------------------------------------------
    # Save raw uploaded audio
    # ----------------------------------------------
    raw_filename = f"raw_{uuid.uuid4()}.webm"
    with open(raw_filename, "wb") as f:
        f.write(await file.read())

    # ----------------------------------------------
    # Convert to WAV using FFmpeg
    # ----------------------------------------------
    wav_filename = f"converted_{uuid.uuid4()}.wav"

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i", raw_filename,
            "-ar", "16000",
            "-ac", "1",
            wav_filename
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    os.remove(raw_filename)

    # ----------------------------------------------
    # Apply VAD
    # ----------------------------------------------
    processed_audio = remove_silence(wav_filename)

    # ----------------------------------------------
    # Speech-to-Text (Whisper)
    # ----------------------------------------------
    with open(processed_audio, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file
        ).text

    os.remove(wav_filename)
    if processed_audio != wav_filename:
        os.remove(processed_audio)

    memory.append({"role": "user", "content": transcript})

    # ----------------------------------------------
    # LLM + Tool Calling
    # ----------------------------------------------
    response = client.chat.completions.create(
        model="gpt-4.1-nano",
        messages=memory,
        tools=tools,
        tool_choice="auto"
    )

    message = response.choices[0].message

    memory.append({
        "role": "assistant",
        "content": message.content,
        "tool_calls": message.tool_calls
    })

    if message.tool_calls:
        for tool_call in message.tool_calls:
            name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            result = tool_functions[name](**args)

            memory.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })

        second_response = client.chat.completions.create(
            model="gpt-4.1-nano",
            messages=memory
        )

        final_text = second_response.choices[0].message.content
        memory.append({"role": "assistant", "content": final_text})

    else:
        final_text = message.content

    # ----------------------------------------------
    # Text-to-Speech
    # ----------------------------------------------
    tts = client.audio.speech.create(
        model="gpt-4o-mini-tts",
        voice="alloy",
        input=final_text
    )

    output_filename = f"output_{uuid.uuid4()}.mp3"
    with open(output_filename, "wb") as f:
        f.write(tts.content)

    return {
        "transcript": transcript,
        "response": final_text,
        "audio_url": f"http://127.0.0.1:8000/audio/{output_filename}"
    }