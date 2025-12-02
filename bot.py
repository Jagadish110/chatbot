from fastapi import FastAPI, UploadFile, File,Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_community.document_loaders import (
    PyPDFLoader, WebBaseLoader, TextLoader,
    UnstructuredPowerPointLoader, UnstructuredExcelLoader, UnstructuredWordDocumentLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, GoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import tempfile
import os

vector_db = None
retriever = None
raw_documents=None
GOOGLE_API_KEY='AIzaSyC7rlg0LdETTRaPejNhyYF8L0-9_82owCM'
from qdrant_client import QdrantClient

qdrant_client = QdrantClient(
    url="https://093f35f9-a6ad-4ed9-94bf-90859fc90f8d.us-east4-0.gcp.cloud.qdrant.io:6333", 
    api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.Xh_A5Wm0LRo5m5qTQcETGmo1hgNFX8hGZr0AyIXSPHc",
)

print(qdrant_client.get_collections())
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


llm = GoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.1,
    max_output_tokens=8192,
    google_api_key=GOOGLE_API_KEY
)

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001",google_api_key=GOOGLE_API_KEY)


class QueryRequest(BaseModel):
    question: str



@app.post("/admin/upload")
async def upload_files(files: list[UploadFile]|None = File(None)):
    global vector_db, retriever, rag_chain,raw_documents

    docs = []
    if files:
        for file in files:
            suffix = file.filename.split(".")[-1]

            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{suffix}") as tmp:
                tmp.write(file.file.read())
                tmp_path = tmp.name

            if suffix == "pdf":
                docs.extend(PyPDFLoader(tmp_path).load())
            elif suffix == "txt":
                docs.extend(TextLoader(tmp_path).load())
            elif suffix == "pptx":
                docs.extend(UnstructuredPowerPointLoader(tmp_path).load())
            elif suffix == "xlsx":
                docs.extend(UnstructuredExcelLoader(tmp_path).load())
            elif suffix in ["doc", "docx"]:
                docs.extend(UnstructuredWordDocumentLoader(tmp_path).load())
            else:
                return {"error": "Unsupported file type"}

    raw_documents=docs.copy()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    documents = splitter.split_documents(docs)

    vector_db = FAISS.from_documents(documents, embedding=embeddings)
    retriever = vector_db.as_retriever(search_kwargs={"k": 5})

 
    return {"status": "uploaded", "chunks": len(documents)}

@app.get('/view documents')
async def view_documents():
    global raw_documents

    if raw_documents:
        text="\n\n".join(doc.page_content for doc in raw_documents)
        preview=text[:]
        return preview
    else:
        return 'Please upload documents'

@app.post("/ask")
async def ask(request: QueryRequest):
    global retriever
    if retriever is None:
        return {"error": "No documents uploaded yet"}
    else:
        prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer only using the given context."),
        ("human",
         """Context:
{context}

Question: {input}""")
    ])

        rag_chain = (
        {
            "context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)),
           "input": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
        answer=rag_chain.invoke(request.question)
        return answer

@app.get("/")
async def root():
    return {"message": "RAG backend running"}
