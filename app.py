import os
import re
import zipfile
from io import BytesIO
from typing import Any, TypedDict

import streamlit as st
import streamlit.components.v1 as components

from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import YoutubeLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.messages import HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END


# ---------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="YouTube to Article Generator",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 YouTube to Article Generator")
st.caption(
    "Turn a YouTube transcript into a summarized webpage article with separate "
    "HTML, CSS, and JavaScript files."
)


# ---------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------
class MessagesState(TypedDict, total=False):
    url: str
    docs: list[Any]
    summary: str
    html: str
    css: str
    js: str

GOOGLE_API_KEY=st.secrets["google_api_key"]
# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def clean_generated_code(code: str) -> str:
    """Remove Markdown code fences if the model returns them."""
    code = code.strip()
    code = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", code)
    code = re.sub(r"\s*```$", "", code)
    return code.strip()


def make_graph(progress_bar, status_text):
    """Build a graph whose summarization node can update Streamlit progress."""

    llm = init_chat_model(
        "google_genai:gemini-3.5-flash-lite",
        api_key=GOOGLE_API_KEY,
    )

    system_prompt = """
You are a recursive summarization engine.

Your job:
- Continuously summarize incoming content.
- Maintain a concise but complete running summary.
- When content grows large, compress older information.
- Preserve key technical details, concepts, examples, and relationships.
- Output ONLY the updated summary.
"""

    agent = create_agent(
        model=llm,
        system_prompt=system_prompt,
        middleware=[
            SummarizationMiddleware(
                model=llm,
                trigger=("tokens", 1000),
                keep=("tokens", 200),
            )
        ],
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=5000,
        chunk_overlap=200,
    )

    def transcript_extractor(state: MessagesState):
        status_text.write("Extracting the YouTube transcript...")
        docs = YoutubeLoader.from_youtube_url(state["url"]).load()
        documents = splitter.split_documents(docs)

        if not documents:
            raise ValueError(
                "No transcript was extracted. Check that the video has "
                "captions available."
            )

        return {"docs": documents}

    def summarizer(state: MessagesState):
        running_summary = ""
        docs = state["docs"]
        total = len(docs)

        prompt = ChatPromptTemplate.from_template("""
You are an expert document summarizer.

Combine the new transcript content with the existing summary.

Requirements:
- Preserve important technical details.
- Preserve examples, explanations and key concepts.
- Remove redundant information.
- Maintain logical continuity.
- Do not invent information.
- Return the complete updated summary.

EXISTING SUMMARY:
{running_summary}

NEW TRANSCRIPT:
{new_context}
""")

        chain = prompt | llm | StrOutputParser()

        for idx, document in enumerate(docs, start=1):
            running_summary = chain.invoke({
            "running_summary": running_summary,
            "new_context": document.page_content})
            progress_bar.progress(
            idx / total,
            text=f"Summarizing transcript: {idx}/{total} chunks")
        status_text.write("Transcript summarization completed.")
        return {"summary": running_summary}
    
    def html_generator(state: MessagesState):
        status_text.write("Generating HTML...")
        prompt = ChatPromptTemplate.from_template("""
You are a professional HTML developer.

Generate a complete, semantic HTML article based on the summary.

STRICT RULES:
1. Generate HTML structure and content ONLY.
2. Do NOT generate CSS or inline styles.
3. Do NOT include <style> tags.
4. Do NOT generate JavaScript.
5. Do NOT include inline event handlers.
6. Link the external stylesheet using:
   <link rel="stylesheet" href="style.css">
7. Link the external JavaScript using:
   <script src="script.js" defer></script>
8. Focus on semantic HTML elements and useful article content.

Return ONLY valid HTML without Markdown code fences or explanations.

SUMMARY:
{summary}
""")
        chain = prompt | llm | StrOutputParser()
        return {"html": clean_generated_code(
            chain.invoke({"summary": state["summary"]})
        )}

    def css_generator(state: MessagesState):
        status_text.write("Generating CSS...")
        prompt = ChatPromptTemplate.from_template("""
You are a professional CSS developer specializing in modern,
responsive article and blog page designs.

Generate CSS that styles the provided HTML.

STRICT RULES:
1. Generate CSS ONLY.
2. Do NOT generate HTML or JavaScript.
3. Do NOT include <style> tags.
4. Use selectors that actually exist in the supplied HTML.
5. Create a clean, modern, professional article layout.
6. Ensure responsive design for desktop, tablet, and mobile.
7. Use consistent typography, spacing, colors, and alignment.
8. Use CSS variables where appropriate.
9. Avoid unnecessary and duplicate rules.

Return ONLY valid CSS without Markdown code fences or explanations.

HTML:
{html_code}
""")
        chain = prompt | llm | StrOutputParser()
        return {"css": clean_generated_code(
            chain.invoke({"html_code": state["html"]})
        )}

    def js_generator(state: MessagesState):
        status_text.write("Generating JavaScript...")
        prompt = ChatPromptTemplate.from_template("""
You are a professional JavaScript developer.

Generate JavaScript that adds useful interactivity to the supplied
HTML and CSS.

STRICT RULES:
1. Generate JavaScript ONLY.
2. Do NOT generate HTML or CSS.
3. Do NOT include <script> or <style> tags.
4. Do NOT use inline JavaScript in HTML elements.
5. Use existing HTML elements, IDs, and classes only.
6. Do not assume elements or IDs that do not exist.
7. Run safely after the DOM loads.
8. Handle missing elements gracefully.
9. Write clean, modular, maintainable JavaScript.
10. Do not use external libraries.
11. Do not modify the HTML or CSS structure.

Return ONLY valid JavaScript without Markdown code fences or explanations.

HTML:
{html_code}

CSS:
{css_code}
""")
        chain = prompt | llm | StrOutputParser()
        return {"js": clean_generated_code(
            chain.invoke({
                "html_code": state["html"],
                "css_code": state["css"],
            })
        )}

    builder = StateGraph(MessagesState)
    builder.add_node("transcript_extractor", transcript_extractor)
    builder.add_node("summarizer", summarizer)
    builder.add_node("html_generator", html_generator)
    builder.add_node("css_generator", css_generator)
    builder.add_node("js_generator", js_generator)

    builder.set_entry_point("transcript_extractor")
    builder.add_edge("transcript_extractor", "summarizer")
    builder.add_edge("summarizer", "html_generator")
    builder.add_edge("html_generator", "css_generator")
    builder.add_edge("css_generator", "js_generator")
    builder.add_edge("js_generator", END)

    return builder.compile()


def make_preview(html_code: str, css_code: str, js_code: str) -> str:
    """Create a self-contained HTML document for the in-app preview."""
    html_code = re.sub(
        r'<link[^>]+href=["\']style\.css["\'][^>]*>',
        "",
        html_code,
        flags=re.IGNORECASE,
    )
    html_code = re.sub(
        r'<script[^>]+src=["\']script\.js["\'][^>]*></script>',
        "",
        html_code,
        flags=re.IGNORECASE,
    )

    style_tag = f"<style>{css_code}</style>"
    script_tag = f"<script>{js_code}</script>"

    if re.search(r"</head>", html_code, flags=re.IGNORECASE):
        html_code = re.sub(
            r"</head>",
            style_tag + "</head>",
            html_code,
            count=1,
            flags=re.IGNORECASE,
        )
    else:
        html_code = style_tag + html_code

    if re.search(r"</body>", html_code, flags=re.IGNORECASE):
        html_code = re.sub(
            r"</body>",
            script_tag + "</body>",
            html_code,
            count=1,
            flags=re.IGNORECASE,
        )
    else:
        html_code += script_tag

    return html_code


def create_zip(files: dict[str, str]) -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for filename, content in files.items():
            archive.writestr(filename, content)
    return buffer.getvalue()


# ---------------------------------------------------------------------
# User input
# ---------------------------------------------------------------------
with st.form("youtube_form"):
    youtube_url = st.text_input(
        "YouTube video URL",
        placeholder="https://www.youtube.com/watch?v=...",
    )
    submitted = st.form_submit_button(
        "Generate article",
        type="primary",
        use_container_width=True,
    )

if submitted:
    if not youtube_url.strip():
        st.warning("Please enter a YouTube URL.")
    elif not (
        "youtube.com/" in youtube_url.lower()
        or "youtu.be/" in youtube_url.lower()
    ):
        st.warning("Please enter a valid YouTube video URL.")
    else:
        progress_bar = st.progress(0, text="Starting...")
        status_text = st.empty()

        try:
            with st.spinner("Processing the video. This may take a while..."):
                graph = make_graph(progress_bar, status_text)
                result = graph.invoke({"url": youtube_url.strip()})

            st.session_state["article_result"] = result
            progress_bar.progress(1.0, text="All steps completed.")
            status_text.success("Your article files are ready.")

        except Exception as exc:
            status_text.error(f"Generation failed: {type(exc).__name__}: {exc}")
            st.exception(exc)


# ---------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------
result = st.session_state.get("article_result")

if result:
    st.divider()
    st.subheader("Generated article")

    summary_tab, preview_tab, html_tab, css_tab, js_tab = st.tabs(
        ["Summary", "Live preview", "HTML", "CSS", "JavaScript"]
    )

    with summary_tab:
        st.text_area(
            "Transcript summary",
            value=result.get("summary", ""),
            height=400,
        )

    with preview_tab:
        preview_html = make_preview(
            result.get("html", ""),
            result.get("css", ""),
            result.get("js", ""),
        )
        components.html(
            preview_html,
            height=750,
            scrolling=True,
        )

    with html_tab:
        st.code(result.get("html", ""), language="html")
        st.download_button(
            "Download index.html",
            data=result.get("html", ""),
            file_name="index.html",
            mime="text/html",
        )

    with css_tab:
        st.code(result.get("css", ""), language="css")
        st.download_button(
            "Download style.css",
            data=result.get("css", ""),
            file_name="style.css",
            mime="text/css",
        )

    with js_tab:
        st.code(result.get("js", ""), language="javascript")
        st.download_button(
            "Download script.js",
            data=result.get("js", ""),
            file_name="script.js",
            mime="text/javascript",
        )

    files_to_download = {
        "index.html": result.get("html", ""),
        "style.css": result.get("css", ""),
        "script.js": result.get("js", ""),
    }

    st.divider()
    st.download_button(
        "⬇️ Download all files (ZIP)",
        data=create_zip(files_to_download),
        file_name="youtube_article_website.zip",
        mime="application/zip",
        type="primary",
        use_container_width=True,
    )
