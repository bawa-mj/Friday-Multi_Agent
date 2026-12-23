# Jarvis Desk

A multi-agent AI personal assistant. A main agent (Friday) understands your request and either uses a tool or hands the task to a specialist agent.

## Features

- Real-time web search for news, weather, prices and more
- Job and internship help, with email drafts based on your profile and resume (it does not send emails)
- Table creation, saved as CSV
- Music playback from YouTube
- Conversation memory while the app is running
- Custom Streamlit UI with a central display screen

## Agents

| Agent | Role |
|---|---|
| Friday (supervisor) | Understands the request and picks a tool or agent |
| Research agent | Searches the web with Tavily |
| Career agent | Reads your profile, searches jobs and writes drafts |

## Tech Stack

Python, LangChain, LangGraph, Groq (`openai/gpt-oss-120b`), Tavily, Streamlit, yt-dlp

## Setup (Windows)

Requires Python 3.11 or later.

```bash
git clone https://github.com/bawa-mj/jarvis-desk.git
cd jarvis-desk
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file:

```
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Optionally add a `profile.md` (your details) and `resume.pdf` in the same folder. Both are ignored by Git.

Run the app:

```bash
streamlit run friday.py
```

## Example Prompts

- What is the weather in Haldwani today?
- Write an email for a GenAI internship
- Make a table comparing Python and Java
- Play a lofi song

## Privacy

Your messages, profile and resume text may be sent to Groq, and search queries to Tavily. Run it locally.

## Future Improvements

- Voice input and replies
- Long-term memory
- PDF question answering

## Author

[Jayant Majumdar](https://github.com/bawa-mj)
