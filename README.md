# 🌶️ TanyaKebun RAG — Chatbot Berkebun Berbasis Dokumen

Final Project — *LLM-Based Tools and Gemini API Integration for Data Scientists* (Hacktiv8).

## Deskripsi

TanyaKebun adalah chatbot **RAG (Retrieval-Augmented Generation)** dengan antarmuka
Streamlit. User meng-upload dokumen PDF (misalnya panduan budidaya cabai atau leaflet
nutrisi hidroponik), lalu chatbot menjawab pertanyaan **berdasarkan isi dokumen
tersebut** menggunakan Google Gemini.

## Arsitektur RAG (sesuai materi Sesi 2)

```
PDF ──> PyPDFLoader ──> Text Splitter ──> Gemini Embeddings ──> FAISS (Vector DB)
                                                                    │
User bertanya ──> pertanyaan di-embed ──> similarity search ────────┘
                                              │
                              Top-3 chunk relevan (retrieval)
                                              │
                          Gemini 2.5 Flash + konteks (generation)
                                              │
                                       Jawaban ke user
```

- **Retrieval Component**: FAISS vector database + `gemini-embedding-001`
- **Augmented-Generation Component**: `gemini-2.5-flash` via LangChain

## Use Case

Education bot domain berkebun (cabai & hidroponik) yang menjawab berdasarkan dokumen —
mengurangi halusinasi dan bisa di-update tanpa melatih ulang model (manfaat utama RAG).

## Parameter Kreatif

| Parameter | Fungsi |
|---|---|
| Upload PDF | Mengganti basis pengetahuan bot secara dinamis |
| Gaya bahasa (Santai/Formal) | Persona via system prompt dinamis |
| Temperature & max tokens | Kontrol kreativitas dan panjang jawaban |
| Memory percakapan | Riwayat chat dikirim ulang sehingga percakapan nyambung |
| Referensi halaman | Bot menampilkan chunk/halaman sumber jawaban |

## Cara Menjalankan

1. Clone repo ini lalu install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Buat Gemini API key gratis di https://aistudio.google.com/apikey
3. Jalankan:
   ```bash
   streamlit run app.py
   ```
4. Masukkan API key di sidebar, upload PDF (2-5 halaman), mulai bertanya.

## Contoh Alur Demo (untuk screenshot)

1. Upload PDF panduan budidaya cabai.
2. Tanya: "Menurut dokumen, berapa jarak tanam yang disarankan?"
3. Tanya sesuatu yang TIDAK ada di dokumen → bot jujur bilang tidak ditemukan.
4. Ganti gaya bahasa Formal ↔ Santai, tunjukkan bedanya.

## Teknologi

- Python + Streamlit
- LangChain (`langchain-google-genai`)
- FAISS (vector database, in-memory)
- Google Gemini (`gemini-2.5-flash` + `gemini-embedding-001`)
