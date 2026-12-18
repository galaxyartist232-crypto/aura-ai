import os
import json
import re
import html
from io import BytesIO

import streamlit as st
from PIL import Image
from pypdf import PdfReader
from docx import Document
from google import genai
import streamlit.components.v1 as components


# ==========================================
# AURA AI CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AURA AI",
    page_icon="🌐",
    layout="wide"
)

MODEL_NAME = "gemini-3.5-flash-lite"


# ==========================================
# DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background: radial-gradient(
        circle at 12% 0%,
        #182b50 0,
        #0b1222 43%,
        #080d18 100%
    );
    color: #edf3ff;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.7rem;
}

.hero {
    padding: 28px;
    border: 1px solid #2a416b;
    border-radius: 24px;
    background: linear-gradient(120deg,#152d50,#211d4b);
    margin-bottom: 20px;
}

.eyebrow {
    font-size: 11px;
    letter-spacing: 2px;
    color: #65e5c1;
    font-weight: 800;
}

.hero h1 {
    font-size: clamp(34px,5vw,54px);
    line-height: 1.05;
    color: #fff;
    margin: 10px 0;
}

.hero p {
    color: #c1cee7;
    max-width: 750px;
}

.tile {
    padding: 20px;
    border: 1px solid #293e62;
    border-radius: 18px;
    background: #111e34;
    min-height: 160px;
}

div[data-testid="stMetric"] {
    background: #111e34;
    border: 1px solid #293e62;
    padding: 14px;
    border-radius: 14px;
}

.stButton>button {
    border-radius: 12px;
    font-weight: 700;
}

[data-testid="stSidebar"] {
    background: #0c1628;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# API CONFIGURATION
# ==========================================

def get_api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        if key:
            return key
    except Exception:
        pass

    return os.getenv("GEMINI_API_KEY", "")


def get_client():
    key = get_api_key()

    if not key:
        raise RuntimeError(
            "Gemini API key is missing. "
            "Add GEMINI_API_KEY in Streamlit Secrets."
        )

    return genai.Client(api_key=key)


def gemini_text(prompt):
    client = get_client()

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text


# ==========================================
# JSON EXTRACTION
# ==========================================

def extract_json(text):
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text.strip(),
        flags=re.I
    )

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start < 0 or end <= start:
        raise ValueError(
            "AI returned an unexpected format. Please try again."
        )

    return json.loads(cleaned[start:end + 1])


# ==========================================
# DOCUMENT READER
# ==========================================

def extract_document(upload):
    data = upload.getvalue()
    name = upload.name.lower()

    if name.endswith(".pdf"):
        reader = PdfReader(BytesIO(data))

        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    if name.endswith(".docx"):
        doc = Document(BytesIO(data))

        return "\n".join(
            paragraph.text
            for paragraph in doc.paragraphs
        )

    if name.endswith((".txt", ".md")):
        return data.decode("utf-8", errors="replace")

    raise ValueError(
        "Use PDF, DOCX, TXT or MD files."
    )


# ==========================================
# ECOVISION AI
# ==========================================

def eco_analyse(image):
    client = get_client()

    prompt = """
Inspect this image for household waste sorting.

Identify the main visible item and classify it into exactly
one best-fit category:

Paper/Cardboard, Plastic, Glass, Metal, Organic,
E-waste, Textile, or General/Uncertain.

Return ONLY JSON:

{
"item": "short item name",
"category": "one category",
"confidence": "High/Medium/Low",
"reason": "brief visual reason",
"guidance": "safe, general sorting guidance",
"cautions": "uncertainties or local-rule caveat"
}

Do not identify hazardous chemicals or claim certainty
when the material cannot be seen clearly.
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[prompt, image]
    )

    if not response.text:
        raise RuntimeError("AI returned an empty image analysis.")

    return extract_json(response.text)


# ==========================================
# OFFLINE LEARNING FALLBACK
# ==========================================

def offline_pack(topic, source):
    words = re.findall(
        r"[A-Za-z][A-Za-z'-]{3,}",
        source or topic
    )

    common = {}

    stop = set("""
    this that with from have were will your their there
    which when where what into also than then them they
    these those because while being been each such very
    more most some
    """.split())

    for word in words:
        if word.lower() not in stop:
            common[word.lower()] = (
                common.get(word.lower(), 0) + 1
            )

    terms = [
        word.title()
        for word, count in sorted(
            common.items(),
            key=lambda x: (-x[1], x[0])
        )[:5]
    ] or ["Main ideas", "Definitions", "Examples"]

    sentences = [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[.!?])\s+",
            source or ""
        )
        if len(sentence.strip()) > 25
    ]

    notes = sentences[:6] or [
        f"Start by understanding the key ideas in {topic}.",
        "Learn important definitions and connect them to examples.",
        "Review the topic and test your understanding."
    ]

    return {
        "title": topic,
        "summary": (
            f"Starter learning outline for {topic}. "
            "Connect a Gemini API key for detailed AI explanations."
        ),
        "notes": notes,
        "branches": [
            {
                "title": term,
                "points": [
                    f"Review the important ideas related to {term}."
                ]
            }
            for term in terms
        ],
        "quiz": [
            {
                "question": (
                    f"Which is one of the extracted key terms "
                    f"for {topic}?"
                ),
                "options": [
                    terms[0],
                    "Unrelated option A",
                    "Unrelated option B",
                    "Unrelated option C"
                ],
                "answer": 0,
                "explanation": (
                    "This term was extracted from the supplied material."
                )
            }
        ]
    }


# ==========================================
# MINDMAP AI
# ==========================================

def create_pack(topic, source, level):

    prompt = f"""
You are an accurate school learning assistant.

Create a study pack for {level}.

Topic: {topic}

Source material:
{source[:18000]}

Use the source as the primary authority.
Do not invent facts.

Return ONLY valid JSON:

{{
"title": "title",
"summary": "2-3 sentence explanation",
"notes": ["6-8 concise notes"],
"branches": [
    {{
        "title": "branch",
        "points": ["point 1", "point 2"]
    }}
],
"quiz": [
    {{
        "question": "question",
        "options": ["A", "B", "C", "D"],
        "answer": 0,
        "explanation": "brief explanation"
    }}
]
}}

Create 4-6 branches and 5 multiple-choice questions.
The answer must be an integer from 0 to 3.
"""

    try:
        return extract_json(gemini_text(prompt)), "Gemini AI"

    except Exception as error:
        return (
            offline_pack(topic, source),
            f"Basic fallback mode: {error}"
        )


# ==========================================
# VISUAL MINDMAP
# ==========================================

def mindmap_svg(pack):

    branches = pack.get("branches", [])[:6]

    height = max(
        430,
        140 + len(branches) * 75
    )

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="100%" viewBox="0 0 1000 {height}">',
        f'<rect width="100%" height="100%" '
        f'rx="20" fill="#0d1830"/>'
    ]

    center_y = height // 2

    title = html.escape(
        str(pack.get("title", "Mind Map"))[:32]
    )

    svg.append(
        f'<rect x="280" y="{center_y-42}" '
        f'width="400" height="84" rx="18" fill="#1c9f91"/>'
    )

    svg.append(
        f'<text x="480" y="{center_y+8}" '
        f'fill="#071c28" text-anchor="middle" '
        f'font-size="24" font-family="Arial" '
        f'font-weight="bold">{title}</text>'
    )

    for i, branch in enumerate(branches):

        y = int(
            (i + 1) * height / (len(branches) + 1)
        )

        label = html.escape(
            str(branch.get("title", "Topic"))[:32]
        )

        svg.append(
            f'<path d="M680 {center_y} '
            f'C760 {center_y},700 {y},760 {y}" '
            f'fill="none" stroke="#6c83bd" stroke-width="3"/>'
        )

        svg.append(
            f'<rect x="750" y="{y-24}" '
            f'width="220" height="48" rx="12" '
            f'fill="#1b2c4c" stroke="#6c83bd"/>'
        )

        svg.append(
            f'<text x="860" y="{y+6}" '
            f'text-anchor="middle" fill="#f0f5ff" '
            f'font-size="16" font-family="Arial">'
            f'{label}</text>'
        )

    svg.append("</svg>")

    return "".join(svg)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("## 🌐 AURA AI")

    st.caption("DUAL INTELLIGENCE PLATFORM")

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "EcoVision AI",
            "MindMap AI",
            "About"
        ]
    )

    st.divider()

    st.caption("Professional Edition · Python")

    if get_api_key():
        st.success("AI key configured")
    else:
        st.warning("AI key not configured")


# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">
            ARTIFICIAL INTELLIGENCE · PROFESSIONAL EDITION
        </div>

        <h1>
            One platform.<br>
            Two intelligent solutions.
        </h1>

        <p>
            Smarter waste sorting meets smarter learning.
            Explore computer-vision-assisted waste analysis
            and AI-powered study tools in one responsive application.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="tile">
            <div class="eyebrow">01 · ENVIRONMENT</div>
            <h2>♻️ EcoVision AI</h2>
            <p>
                Upload a waste photo and receive an AI estimate
                of its category, visual reasoning and sorting guidance.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="tile">
            <div class="eyebrow">02 · EDUCATION</div>
            <h2>🧠 MindMap AI</h2>
            <p>
                Turn a topic or study document into concise notes,
                a visual mind map and practice questions.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    c1, c2, c3 = st.columns(3)

    c1.metric("AI modules", "02")
    c2.metric("Device support", "Mobile + PC")
    c3.metric("Core language", "Python")

    st.info(
        "Select a module from the sidebar. "
        "On Android, tap the ☰ menu to open navigation."
    )


# ==========================================
# ECOVISION PAGE
# ==========================================

elif page == "EcoVision AI":

    st.title("♻️ EcoVision AI")

    st.write(
        "Upload a clear image containing one main item. "
        "The AI will estimate its waste category."
    )

    upload = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if upload:

        try:
            image = Image.open(upload).convert("RGB")

            left, right = st.columns([1, 1])

            with left:
                st.image(
                    image,
                    caption="Uploaded image",
                    use_container_width=True
                )

            with right:

                if st.button(
                    "Analyse waste",
                    type="primary",
                    use_container_width=True
                ):

                    with st.spinner("Analysing image with AI…"):

                        try:
                            st.session_state.eco_result = (
                                eco_analyse(image)
                            )

                        except Exception as error:
                            st.error(str(error))

                result = st.session_state.get("eco_result")

                if result:

                    st.subheader(
                        result.get("item", "Detected item")
                    )

                    st.metric(
                        "Predicted category",
                        result.get("category", "Uncertain")
                    )

                    st.write(
                        "**Confidence:**",
                        result.get("confidence", "Not provided")
                    )

                    st.write(
                        "**Why:**",
                        result.get("reason", "")
                    )

                    st.write(
                        "**Suggested action:**",
                        result.get("guidance", "")
                    )

                    if result.get("cautions"):
                        st.caption(result["cautions"])

        except Exception as error:
            st.error(f"Image error: {error}")

    st.warning(
        "AI predictions can be incorrect. Follow local municipal "
        "recycling rules. This tool is not for identifying "
        "hazardous materials."
    )


# ==========================================
# MINDMAP PAGE
# ==========================================

elif page == "MindMap AI":

    st.title("🧠 MindMap AI")

    st.write(
        "Create study notes, a visual mind map and a quiz "
        "from a topic or your own study material."
    )

    tab1, tab2 = st.tabs([
        "Enter a topic",
        "Upload study material"
    ])

    with tab1:

        topic = st.text_input(
            "Topic",
            placeholder="e.g. Class 9 Science — Tissues"
        )

        text = st.text_area(
            "Optional textbook text / instructions",
            height=130
        )

        level = st.selectbox(
            "Learning level",
            [
                "Class 6–8",
                "Class 9–10",
                "Class 11–12",
                "General"
            ]
        )

        if st.button(
            "Generate learning pack",
            type="primary",
            key="topic"
        ):

            if topic.strip():

                with st.spinner(
                    "Creating your learning pack…"
                ):

                    pack, status = create_pack(
                        topic,
                        text,
                        level
                    )

                    st.session_state.pack = pack
                    st.session_state.pack_status = status

            else:
                st.warning("Please enter a topic.")

    with tab2:

        file = st.file_uploader(
            "Upload PDF, DOCX, TXT or MD",
            type=["pdf", "docx", "txt", "md"]
        )

        doc_topic = st.text_input(
            "Document title / topic",
            key="doc_topic"
        )

        doc_level = st.selectbox(
            "Learning level",
            [
                "Class 6–8",
                "Class 9–10",
                "Class 11–12",
                "General"
            ],
            key="doc_level"
        )

        if st.button(
            "Read and generate",
            type="primary",
            key="doc"
        ):

            if file:

                try:
                    extracted = extract_document(file)

                    if len(extracted.strip()) < 50:

                        st.warning(
                            "Not enough selectable text found. "
                            "Scanned PDFs may need OCR first."
                        )

                    else:

                        with st.spinner(
                            "Reading your document…"
                        ):

                            pack, status = create_pack(
                                doc_topic or file.name,
                                extracted,
                                doc_level
                            )

                            st.session_state.pack = pack
                            st.session_state.pack_status = status

                except Exception as error:
                    st.error(str(error))

            else:
                st.warning("Upload a document first.")

    # DISPLAY GENERATED PACK

    pack = st.session_state.get("pack")

    if pack:

        st.divider()

        st.caption(
            st.session_state.get("pack_status", "")
        )

        st.header(
            pack.get("title", "Study Pack")
        )

        st.write(
            pack.get("summary", "")
        )

        st.subheader("Quick notes")

        for note in pack.get("notes", []):
            st.markdown(f"- {note}")

        st.subheader("Visual mind map")

        svg = mindmap_svg(pack)

        components.html(
            svg,
            height=max(
                440,
                140 + len(
                    pack.get("branches", [])[:6]
                ) * 75
            ),
            scrolling=True
        )

        st.download_button(
            "Download mind map SVG",
            svg.encode(),
            file_name="aura_mindmap.svg",
            mime="image/svg+xml"
        )

        notes_text = (
            pack.get("title", "Study Pack")
            + "\n\n"
            + pack.get("summary", "")
            + "\n\n"
            + "\n".join(
                "• " + note
                for note in pack.get("notes", [])
            )
        )

        st.download_button(
            "Download notes TXT",
            notes_text.encode(),
            file_name="aura_study_notes.txt",
            mime="text/plain"
        )

        st.subheader("Knowledge check")

        for i, question in enumerate(
            pack.get("quiz", [])
        ):

            st.markdown(
                f"**{i+1}. {question.get('question', '')}**"
            )

            options = question.get("options", [])

            if options:

                choice = st.radio(
                    "Answer",
                    options,
                    key=f"quiz_{i}",
                    label_visibility="collapsed"
                )

                if st.button(
                    "Check",
                    key=f"check_{i}"
                ):

                    index = options.index(choice)

                    if index == question.get("answer"):
                        st.success("Correct!")

                    else:
                        st.info(
                            "Try again. "
                            + question.get("explanation", "")
                        )

    else:

        st.info(
            "Enter a topic or upload study material to get started."
        )


# ==========================================
# ABOUT PAGE
# ==========================================

else:

    st.title("About AURA AI")

    st.write(
        "AURA AI is an educational prototype combining "
        "environmental awareness and learning support."
    )

    st.subheader("AI technology")

    st.markdown("""
    - **EcoVision:** Gemini multimodal AI interprets uploaded
      images and explains likely waste categories.

    - **MindMap:** Gemini generates structured study content,
      quizzes and a visual SVG mind map.

    - **Document reading:** PyPDF and python-docx extract
      text from supported study files.
    """)

    st.warning(
        "Verify educational answers against your textbook. "
        "Do not rely on image predictions as official "
        "waste-disposal decisions."
    )
