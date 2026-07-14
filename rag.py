from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

from langchain_classic.chains import RetrievalQA

from llm import GroqLLM

from dotenv import load_dotenv
import os

load_dotenv()

class RAGChainChat:
    def __init__(self):
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            api_key=os.getenv("GEMINI_API_KEY")
        )
        self.vector_store = Chroma(
            embedding_function=self.embeddings,
            collection_name="scholarship_data",
            persist_directory="./vector_db"
        )

    def process_data(self, file_path: str = "./scholarship_info.pdf"):
        self.loader = PyPDFLoader(file_path)
        pages = self.loader.load()

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=200,
            chunk_overlap=50
        )

        
        chunks = self.splitter.split_documents(pages)

        self.vector_store.add_documents(chunks)

    def rag_retriever(self, k: int = 2):
        retriever = self.vector_store.as_retriever(search_kwargs={"k": k})
        return retriever

    def rag_chain_chat(self, query: str):
        retriever = self.rag_retriever()
        
        groq_llm = GroqLLM()
        llm = groq_llm.get_llm()

        rag_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            return_source_documents=True
        )

        response = rag_chain.invoke(query)

        return response["result"]

if __name__ == "__main__":
    rag_chat = RAGChainChat()
    rag_chat.process_data()

    user_input = input("Ask a question about the scholarship:\n")
    print(rag_chat.rag_chain_chat(user_input))