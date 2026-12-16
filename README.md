# 🎬 YouTube to Article Generator

An AI-powered application that transforms YouTube videos into well-structured, responsive webpage articles using their transcripts.

The application extracts a video's transcript, generates a cumulative summary using an LLM, and converts that summary into three separate frontend files: **HTML, CSS, and JavaScript**.

Built using **LangGraph, LangChain, Google Gemini, and Streamlit**.

**DEMO: ** [abhinay-youtube-to-article](https://abhinay-youtube-to-article.streamlit.app/)

## ✨ Features

- **YouTube Transcript Extraction:** Extracts available video transcripts using LangChain's `YoutubeLoader`.
- **Recursive Text Chunking:** Splits long transcripts into manageable chunks using `RecursiveCharacterTextSplitter`.
- **AI-Powered Summarization:** Maintains a cumulative summary across transcript chunks to preserve context and important information.
- **Automated HTML Generation:** Creates semantic HTML articles based on the generated summary.
- **Automated CSS Generation:** Produces modern, responsive styling for the generated webpage.
- **Automated JavaScript Generation:** Adds useful interactivity using JavaScript.
- **Live Preview:** Preview the generated webpage directly within Streamlit.
- **Individual Downloads:** Download HTML, CSS, and JavaScript files separately.
- **ZIP Export:** Download all three generated files together in a ZIP archive.
- **Progress Tracking:** Monitor transcript extraction, summarization, and code generation.

## 🏗️ Architecture

The application uses LangGraph to orchestrate a sequential workflow.

```mermaid
flowchart TD
    A([YouTube URL]) --> B[Transcript Extraction]
    B --> C[Recursive Text Splitting]
    C --> D[Transcript Summarization]
    D --> E[HTML Generation]
    E --> F[CSS Generation]
    F --> G[JavaScript Generation]
    G --> H[Live Preview]
    G --> I[Individual Downloads]
    G --> J[ZIP Export]
```

### Workflow Explanation

1. **Transcript Extraction:** Retrieves the available transcript from the supplied YouTube video URL.
2. **Text Splitting:** Divides the transcript into smaller chunks with overlapping context.
3. **Summarization:** Processes transcript chunks sequentially using an LLM. Each new chunk is combined with the existing summary to maintain continuity.
4. **HTML Generation:** Generates a complete semantic HTML article using the final summary.
5. **CSS Generation:** Generates responsive CSS based on the previously generated HTML structure.
6. **JavaScript Generation:** Generates JavaScript using the existing HTML and CSS as context.
7. **Preview and Export:** Combines the generated files for an in-app preview and provides individual and ZIP downloads.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Streamlit | Web interface |
| LangChain | LLM integration and prompt management |
| LangGraph | Workflow orchestration |
| Google Gemini | Transcript summarization and code generation |
| YoutubeLoader | YouTube transcript extraction |
| RecursiveCharacterTextSplitter | Transcript chunking |

## 📂 Project Structure

```text
YouTubeVideo-to-Article-generator/
│
├── app.py                 # Main Streamlit application
├── requirements.txt       # Project dependencies
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/abhinay12890/YouTubeVideo-to-Article.git

cd YouTubeVideo-to-Article
```

### 2. Create a virtual environment

Using `uv`:

```bash
uv venv
```

Activate it on Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
uv pip install streamlit langchain langchain-google-genai langchain-community langchain-text-splitters langgraph youtube-transcript-api
```

Alternatively, install from the requirements file:

```bash
uv pip install -r requirements.txt
```

### 4. Configure the Google API key

Create a `.streamlit` directory in the project root and add a `secrets.toml` file.

```toml
google_api_key = "YOUR_GOOGLE_API_KEY"
```

Obtain your API key from [Google AI Studio](https://aistudio.google.com/).

**Important:** Never commit your API key or `secrets.toml` file to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🚀 Usage

1. Launch the Streamlit application.
2. Enter a valid YouTube video URL.
3. Click **Generate article**.
4. Wait for transcript extraction, summarization, and code generation to complete.
5. Explore the generated transcript summary.
6. View the webpage using the Live Preview tab.
7. Inspect the generated HTML, CSS, and JavaScript.
8. Download individual files or export everything as a ZIP archive.

## 📦 Generated Output

The application generates the following files:

```text
generated-article/
│
├── index.html
├── style.css
└── script.js
```

These files can be used together as a standalone frontend webpage.

## ⚠️ Limitations

- **Transcript Availability:** The application relies on YouTube transcripts. Videos without accessible transcripts or captions cannot currently be processed.
- **Transcript Quality:** Generated articles depend on the quality and completeness of the extracted transcript.
- **LLM Output:** Generated HTML, CSS, and JavaScript may occasionally require manual review or adjustments.
- **Processing Time:** Longer videos require more summarization iterations and LLM calls.
- **API Usage:** Processing videos involves multiple LLM requests, so API usage and rate limits may apply.

## 🔮 Future Improvements

- Support video transcription when captions are unavailable.
- Add multiple article templates and design themes.
- Allow users to edit and regenerate individual sections.
- Implement hierarchical summarization for very long transcripts.
- Add support for generating downloadable PDF articles.
- Improve generated code validation and error handling.

## 👨‍💻 Author

**Abhinay Kalavakuri**

- GitHub: [abhinay12890](https://github.com/abhinay12890)

---

⭐ If you find this project useful, consider giving the repository a star!
