# Talk To Your PDF

Talk To Your PDF is a voice-driven assistant for asking questions about uploaded documents. It lets you upload a PDF or text file, ask a question by speaking, and receive both a text answer and a spoken answer back.

The app uses Whisper for speech-to-text, stores document chunks in a Chroma vector store with OpenAI embeddings, answers questions through a LangChain retrieval QA chain backed by an OpenAI chat model, and generates audio responses with Microsoft Edge TTS.

## Features

- Upload PDF or TXT documents.
- Ask questions using your microphone in the browser.
- Transcribe spoken questions with Whisper.
- Retrieve relevant document chunks from Chroma.
- Generate answers with an OpenAI LLM through LangChain.
- Play spoken answers generated with Edge TTS.
- Clear the stored document memory from the chat interface.

## Tech Stack

- Backend: Python, FastAPI, Uvicorn
- Speech-to-text: OpenAI Whisper
- Text-to-speech: Microsoft Edge TTS
- LLM and embeddings: OpenAI
- Retrieval pipeline: LangChain
- Vector store: ChromaDB
- Frontend: HTML, Tailwind CSS, vanilla JavaScript

## Setup

Clone the repository:

```bash
git clone https://github.com/aryan8736/talk-to-your-pdf.git
cd talk-to-your-pdf
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root and add your OpenAI API key:

```text
OPENAI_API_KEY="sk-your-api-key"
```

Install FFmpeg, which Whisper needs for audio processing. On Windows, download it from ffmpeg.org and add the `bin` directory to your `PATH`.

## Run

Start the backend:

```bash
python main.py
```

The FastAPI server runs on port `8001`.

Open `chat.html` in your browser, upload a document with the paperclip icon, then use the microphone button to ask a question.

## Local Data

The app creates local runtime folders for uploaded documents, generated audio, and Chroma vector-store data. These are ignored by Git.
