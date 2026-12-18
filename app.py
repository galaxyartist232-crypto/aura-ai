import os
import re
import json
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

MODEL_CANDIDATES = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite"
]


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

.stButton > button {
    border-radius: 12px;
    font-weight: 700;
}

[data-testid="stSidebar"] {
    background: #0c1628;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# GEMINI API CONFIGURATION
# ==========================================

def get_api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        if key:
            return str(key).strip()
    except Exception:
        pass

    return os.getenv("GEMINI_API_KEY", "").strip()


def get_client():
    api_key = get_api_key()

    if not api_key:
        raise RuntimeError(
            "Gemini API key is missing. Add GEMINI_API_KEY "
            "to your Streamlit Secrets."
        )

    return genai.Client(api_key=api_key)


def gemini_generate(contents):
    client = get_client()
    errors = []

    for model_name in MODEL_CANDIDATES:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents
            )

            if not response.text:
                raise RuntimeError(
                    "Gemini returned an empty response."
                )

            return response.text, model_name

        except Exception as error:
            errors.append(
                f"{model_name}: {str(error)}"
            )

    raise RuntimeError(
        "Gemini could not generate a response with "
        "the configured models.\n\n"
        + "\n\n".join(errors)
        + "\n\nCheck your API key, model access and quota."
    )


# ==========================================
# JSON EXTRACTION
# ==========================================

def extract_json(response_text):
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response_text.strip(),
        flags=re.I
    )

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1 or end <= start:
        raise ValueError(
            "The AI returned an invalid JSON response. "
            "Please try again."
        )

    return json.loads(cleaned[start:end + 1])


def normalize_pack(pack, topic):
    if not isinstance(pack, dict):
        raise ValueError("Invalid study pack received.")

    pack.setdefault("title", topic)
    pack.setdefault("summary", "")
    pack.setdefault("notes", [])
    pack.setdefault("branches", [])
    pack.setdefault("quiz", [])

    for key in ["notes", "branches", "quiz"]:
        if not isinstance(pack[key], list):
            pack[key] = []

    return pack


# ==========================================
# DOCUMENT READER
# ==========================================

def extract_document(upload):
    data = upload.getvalue()
    filename = upload.name.lower()

    if filename.endswith(".pdf"):
        reader = PdfReader(BytesIO(data))

        if reader.is_encrypted:
            raise ValueError(
                "This PDF is password-protected."
            )

        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    if filename.endswith(".docx"):
        document = Document(BytesIO(data))

        return "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

    if filename.endswith((".txt", ".md")):
        return data.decode(
            "utf-8",
            errors="replace"
        )

    raise ValueError(
        "Please upload a PDF, DOCX, TXT or MD file."
    )


# ==========================================
# ECOVISION AI
# ==========================================

def eco_analyse(uploaded_image):
    prompt = """
Inspect this image for household waste sorting.

Identify the main visible item and classify it into exactly
one best-fit category:

Paper/Cardboard, Plastic, Glass, Metal, Organic,
E-waste, Textile, or General/Uncertain.

Return ONLY valid JSON in this format:

{
    "item": "short item name",
    "category": "one category",
    "confidence": "High/Medium/Low",
    "reason": "brief visual reason",
    "guidance": "safe general sorting guidance",
    "cautions": "uncertainties or local-rule caveat"
}

Do not identify hazardous chemicals.
Do not claim certainty when the material cannot be
seen clearly.
"""

    response_text, model_used = gemini_generate(
        [prompt, uploaded_image]
    )

    result = extract_json(response_text)

    if not isinstance(result, dict):
        raise ValueError("Invalid image analysis response.")

    return result, model_used


# ==========================================
# OFFLINE LEARNING FALLBACK
# ==========================================

def offline_pack(topic, source):
    words = re.findall(
        r"[A-Za-z][A-Za-z'-]{3,}",
        source or topic
    )

    stop_words = set("""
    this that with from have were will your their there
    which when where what into also than then them they
    these those because while being been each such very
    more most some about after before under over between
    """.split())

    counts = {}

    for word in words:
        word = word.lower()

        if word not in stop_words:
            counts[word] = counts.get(word, 0) + 1

    terms = [
        word.title()
        for word, count in sorted(
            counts.items(),
            key=lambda item: (-item[1], item[0])
        )[:5]
    ]

    if not terms:
        terms = [
            "Main ideas",
            "Definitions",
            "Examples"
        ]

    sentences = [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[.!?])\s+",
            source or ""
        )
        if len(sentence.strip()) > 25
    ]

    notes = sentences[:6] or [
        f"Understand the key ideas in {topic}.",
        "Learn the important definitions.",
        "Connect ideas with examples.",
        "Review the topic regularly."
    ]

    return {
        "title": topic,
        "summary": (
            f"Basic learning outline for {topic}. "
            "Gemini was unavailable, so these are "
            "basic extracted notes, not AI-generated explanations."
        ),
        "notes": notes,
        "branches": [
            {
                "title": term,
                "points": [
                    f"Review important ideas related to {term}."
                ]
            }
            for term in terms
        ],
        "quiz": [
            {
                "question": (
                    f"Which term was extracted from "
                    f"the material about {topic}?"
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

Use the supplied source as the primary authority.
Do not invent facts.
Use simple language suitable for the learning level.

Return ONLY valid JSON:

{{
    "title": "title",
    "summary": "2-3 sentence explanation",
    "notes": [
        "concise note 1",
        "concise note 2"
    ],
    "branches": [
        {{
            "title": "branch title",
            "points": [
                "point 1",
                "point 2"
            ]
        }}
    ],
    "quiz": [
        {{
            "question": "question",
            "options": [
                "Option A",
                "Option B",
                "Option C",
                "Option D"
            ],
            "answer": 0,
            "explanation": "brief explanation"
        }}
    ]
}}

Create 4-6 mind map branches.
Create 5 multiple-choice questions.
Each question must have exactly 4 options.
The answer must be an integer from 0 to 3.
"""

    try:
        response_text, model_used = gemini_generate(prompt)

        pack = extract_json(response_text)
        pack = normalize_pack(pack, topic)

        return pack, f"Gemini AI · {model_used}"

    except Exception as error:
        return (
            offline_pack(topic, source),
            "Basic fallback mode. Gemini error: " + str(error)
        )


# ==========================================
# VISUAL MIND MAP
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
        f'<rect x="280" y="{center_y - 42}" '
        f'width="400" height="84" rx="18" '
        f'fill="#1c9f91"/>'
    )

    svg.append(
        f'<text x="480" y="{center_y + 8}" '
        f'fill="#071c28" text-anchor="middle" '
        f'font-size="24" font-family="Arial" '
        f'font-weight="bold">{title}</text>'
    )

    for index, branch in enumerate(branches):
        if not isinstance(branch, dict):
            continue

        y = int(
            (index + 1) * height / (len(branches) + 1)
        )

        label = html.escape(
            str(branch.get("title", "Topic"))[:32]
        )

        svg.append(
            f'<path d="M680 {center_y} '
            f'C760 {center_y},700 {y},760 {y}" '
            f'fill="none" stroke="#6c83bd" '
            f'stroke-width="3"/>'
        )

        svg.append(
            f'<rect x="750" y="{y - 24}" '
            f'width="220" height="48" rx="12" '
            f'fill="#1b2c4c" stroke="#6c83bd"/>'
        )

        svg.append(
            f'<text x="860" y="{y + 6}" '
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
# OVERVIEW PAGE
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
            Explore AI-assisted waste analysis and
            AI-powered study tools in one application.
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
                Upload a waste photo and receive an estimate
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
                Turn a topic or study document into notes,
                a visual mind map and practice questions.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    col_a, col_b, col_c = st.columns(3)

    col_a.metric("AI modules", "02")
    col_b.metric("Device support", "Mobile + PC")
    col_c.metric("Core language", "Python")

    st.info(
        "Select a module from the sidebar. "
        "On Android, tap ☰ to open navigation."
    )


# ==========================================
# ECOVISION AI PAGE
# ==========================================

elif page == "EcoVision AI":

    st.title("♻️ EcoVision AI")

    st.write(
        "Upload a clear image containing one main item. "
        "The AI will estimate its waste category."
    )

    upload = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"],
        key="eco_upload"
    )

    if upload:

        try:
            image = Image.open(upload).convert("RGB")

            signature = upload.name + str(upload.size)

            if st.session_state.get("eco_signature") != signature:
                st.session_state.pop("eco_result", None)
                st.session_state.pop("eco_model", None)
                st.session_state["eco_signature"] = signature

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

                    with st.spinner("Analysing image with AI..."):

                        try:
                            result, model_used = eco_analyse(image)

                            st.session_state.eco_result = result
                            st.session_state.eco_model = model_used

                        except Exception as error:
                            st.session_state.pop("eco_result", None)
                            st.error(str(error))

                result = st.session_state.get("eco_result")

                if result:

                    st.success(
                        "Analysis completed · "
                        + st.session_state.get("eco_model", "")
                    )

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
# MINDMAP AI PAGE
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
            key="topic_button"
        ):

            if topic.strip():

                with st.spinner("Creating your learning pack..."):

                    pack, status = create_pack(
                        topic.strip(),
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
            type=["pdf", "docx", "txt", "md"],
            key="study_upload"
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
            key="doc_button"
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

                        with st.spinner("Reading your document..."):

                            pack, status = create_pack(
                                doc_topic.strip() or file.name,
                                extracted,
                                doc_level
                            )

                            st.session_state.pack = pack
                            st.session_state.pack_status = status

                except Exception as error:
                    st.error(str(error))

            else:
                st.warning("Upload a document first.")

    # ======================================
    # DISPLAY STUDY PACK
    # ======================================

    pack = st.session_state.get("pack")

    if pack:

        st.divider()

        status = st.session_state.get(
            "pack_status",
            ""
        )

        if status.startswith("Basic fallback mode"):
            st.warning(status)
        else:
            st.success(status)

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
                140 + len(pack.get("branches", [])[:6]) * 75
            ),
            scrolling=True
        )

        st.download_button(
            "Download mind map SVG",
            svg.encode("utf-8"),
            file_name="aura_mindmap.svg",
            mime="image/svg+xml"
        )

        notes_text = (
            pack.get("title", "Study Pack")
            + "\n\n"
            + pack.get("summary", "")
            + "\n\n"
            + "\n".join(
                "• " + str(note)
                for note in pack.get("notes", [])
            )
        )

        st.download_button(
            "Download notes TXT",
            notes_text.encode("utf-8"),
            file_name="aura_study_notes.txt",
            mime="text/plain"
        )

        st.subheader("Knowledge check")

        for index, question in enumerate(
            pack.get("quiz", [])
        ):

            if not isinstance(question, dict):
                continue

            st.markdown(
                f"**{index + 1}. "
                f"{question.get('question', '')}**"
            )

            options = question.get("options", [])

            if not isinstance(options, list) or not options:
                st.warning("This question has no answer options.")
                continue

            choice = st.radio(
                "Answer",
                options,
                key=f"quiz_answer_{index}",
                label_visibility="collapsed"
            )

            if st.button(
                "Check",
                key=f"quiz_check_{index}"
            ):

                try:
                    correct_answer = int(
                        question.get("answer", -1)
                    )
                except (TypeError, ValueError):
                    correct_answer = -1

                selected_index = options.index(choice)

                if selected_index == correct_answer:
                    st.success("Correct!")
                    st.info(
                        question.get("explanation", "")
                    )
                else:
                    st.info(
                        "Try again. "
                        + str(question.get("explanation", ""))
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
    - **EcoVision:** Gemini multimodal AI analyses uploaded
      images and estimates waste categories.

    - **MindMap:** Gemini generates structured study content,
      quizzes and visual SVG mind maps.

    - **Document reading:** PyPDF and python-docx extract
      text from supported study files.
    """)

    st.warning(
        "Verify educational answers against your textbook. "
        "Do not rely on image predictions as official "
        "waste-disposal decisions."
    )
