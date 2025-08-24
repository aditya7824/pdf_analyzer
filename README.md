# pdf Analyzer

This is a Streamlit-based application that allows you to chat with your PDF documents using Google's Gemini AI. Ask questions about your uploaded PDFs and get responses based on the document content.

## Features

- **📁 Multi-PDF Upload**: Process multiple PDF files simultaneously
- **📝 Automatic Summarization**: Get concise summaries of each document
- **🔍 Context-Aware Answers**: Answers are generated from PDF content when relevant
- **🌐 General Knowledge**: For unrelated questions, uses Gemini's general knowledge

## Steps to run

1. **Clone or download this repository:** git clone https://github.com/aditya7824/pdf_analyzer.git
2. **Go to the project folder:** cd pdf_analyzer
3. **Create a virtual environment based on your OS (recommended):**
   - python -m venv venv  (e.g. for Windows)
   - venv\Scripts\activate
4. **Install dependencies:** pip install -r requirements.txt
5. **Create .env file in the root directory:** Get the key from Google AI Studio
   - GEMINI_API_KEY=your_api_key_here 
6. **Run the application:** python -m streamlit run app.py
