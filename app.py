import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ================== Konfigurasi Halaman ==================
st.set_page_config(page_title="TanyaKebun 🌶️", page_icon="🌶️")

st.title("🌶️ TanyaKebun RAG")
st.caption("Chatbot berkebun berbasis dokumen (RAG) — Gemini + LangChain + FAISS")

# ================== Sidebar ==================
with st.sidebar:
    st.header("⚙️ Pengaturan")

    api_key = st.text_input("Gemini API Key", type="password",
                            help="Buat gratis di https://aistudio.google.com/apikey")

    gaya = st.radio("Gaya bahasa", ["Santai", "Formal"], index=0)

    temperature = st.slider("Temperature (kreativitas)", 0.0, 2.0, 0.7, 0.1)
    max_tokens = st.slider("Max output tokens", 256, 2048, 1024, 64)

    st.divider()
    st.header("📄 Dokumen (RAG)")
    pdf_file = st.file_uploader(
        "Upload PDF (2-5 halaman)", type="pdf",
        help="Contoh: panduan budidaya cabai, leaflet nutrisi hidroponik"
    )

    if st.button("🗑️ Hapus riwayat chat"):
        st.session_state.messages = []
        st.rerun()

# ================== Bangun Vector Database ==================
def bangun_vectorstore(file_bytes: bytes, _api_key: str):
    """PDF -> teks -> chunk -> embedding -> FAISS (in-memory)."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    # 1. Load dokumen
    docs = PyPDFLoader(tmp_path).load()

    # 2. Split menjadi chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150
    )
    chunks = splitter.split_documents(docs)

    # 3. Embedding + simpan ke vector database FAISS
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001", google_api_key=_api_key
    )
    return FAISS.from_documents(chunks, embeddings), len(chunks)


if pdf_file and api_key:
    # Hanya proses ulang jika file berubah
    if st.session_state.get("pdf_name") != pdf_file.name:
        with st.spinner("Memproses dokumen: split → embedding → indexing..."):
            vs, n_chunks = bangun_vectorstore(pdf_file.getvalue(), api_key)
            st.session_state.vectorstore = vs
            st.session_state.pdf_name = pdf_file.name
        st.sidebar.success(f"✅ {pdf_file.name} terindeks ({n_chunks} chunks)")
    else:
        st.sidebar.info(f"📚 Aktif: {st.session_state.pdf_name}")

# ================== System Prompt (Persona) ==================
if gaya == "Santai":
    gaya_instruksi = "Gunakan bahasa Indonesia santai dan ramah, emoji secukupnya."
else:
    gaya_instruksi = "Gunakan bahasa Indonesia formal dan profesional, tanpa emoji."

SYSTEM_PROMPT = f"""
Kamu adalah TanyaKebun, asisten virtual ahli berkebun rumahan (cabai,
hidroponik, nutrisi tanaman, hama & penyakit) untuk iklim tropis Indonesia.

Aturan:
- {gaya_instruksi}
- Jawab ringkas dan praktis, maksimal sekitar 150 kata.
- Jika tersedia KONTEKS DOKUMEN, jawab berdasarkan konteks tersebut dan
  sebutkan bahwa jawaban bersumber dari dokumen. Jika jawaban tidak ada di
  konteks, katakan tidak ditemukan di dokumen, lalu jawab dengan pengetahuan
  umum (beri tanda bahwa itu di luar dokumen).
- Tolak dengan sopan pertanyaan di luar topik berkebun.
"""

# ================== Riwayat Chat ==================
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])

# ================== Input & Respons ==================
prompt = st.chat_input("Tanya sesuatu dari dokumen atau soal berkebun...")

if prompt:
    if not api_key:
        st.warning("Masukkan Gemini API Key di sidebar dulu ya!")
        st.stop()

    st.session_state.messages.append({"role": "user", "text": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # ---------- Tahap RETRIEVAL ----------
    konteks = ""
    sumber = []
    if "vectorstore" in st.session_state:
        hasil = st.session_state.vectorstore.similarity_search(prompt, k=3)
        konteks = "\n\n---\n\n".join(d.page_content for d in hasil)
        sumber = [f"hal. {d.metadata.get('page', '?') + 1}" for d in hasil]

    # ---------- Tahap AUGMENTED-GENERATION ----------
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=temperature,
        max_output_tokens=max_tokens,
        thinking_budget=0,
    )

    isi_user = prompt
    if konteks:
        isi_user = f"KONTEKS DOKUMEN:\n{konteks}\n\nPERTANYAAN: {prompt}"

    riwayat = [("system", SYSTEM_PROMPT)]
    for msg in st.session_state.messages[:-1]:
        peran = "human" if msg["role"] == "user" else "ai"
        riwayat.append((peran, msg["text"]))
    riwayat.append(("human", isi_user))

    with st.chat_message("assistant"):
        with st.spinner("Mencari di dokumen & menyusun jawaban..."):
            try:
                jawaban = llm.invoke(riwayat).content
                st.markdown(jawaban)
                if sumber:
                    st.caption("📄 Referensi chunk: " + ", ".join(sumber))
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")
                st.stop()

    st.session_state.messages.append({"role": "assistant", "text": jawaban})
