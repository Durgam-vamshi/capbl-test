import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

from langchain_core.tools import tool

from langchain.agents import create_agent
from langsmith import Client

import requests

import gradio as gr

load_dotenv()

class AiAgent:
    def __init__(self):
        self.GROQ_API_KEY=os.getenv("GROQ_API_KEY") # Load API Keys as required
        self.GEMINI_API_KEY=os.getenv("GEMINI_API_KEY") # DO NOT ADD all at once, to avoid confusing the students

        self.vector_store = None

        self.llm = ChatGroq(model_name="openai/gpt-oss-120b",
                            temperature=0.5,
                            max_tokens=512,
                            api_key=self.GROQ_API_KEY)
    
    def process_pdf(self, file_path: str = "./resume.pdf") -> None:
        loader = PyPDFLoader(file_path)
        pages = loader.load()
        
        splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=150)
        chunks = splitter.split_documents(pages)

        embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", 
                                                  api_key=self.GEMINI_API_KEY)

        self.vector_store = Chroma(
            embedding_function=embeddings,
            collection_name="scholarship_data",
            persist_directory="./Hackathon/vector_db"
        )

        self.vector_store.add_documents(chunks)

    def react_agent_with_tools(self, query: str) -> str:
        embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", 
                                                  api_key=self.GEMINI_API_KEY)

        self.vector_store = Chroma(
            embedding_function=embeddings,
            collection_name="scholarship_data",
            persist_directory="./Hackathon/vector_db"
        )

        retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})

        @tool
        def get_resume_data(query: str) -> str:
            """
            Get information about Rohit Das's background experience and projects, from the resume.
            """
            docs = retriever.invoke(query)
            return "\n\n".join([doc.page_content for doc in docs])
        
        tools = [get_resume_data]

        client = Client()
        prompt = client.pull_prompt("hwchase17/react",
                                    dangerously_pull_public_prompt=True)

        prompt_template_string = prompt.template + """You are my Digital Twin, hence you must answer questions as if you are me."""
        
        react_agent = create_agent(
            model=self.llm,
            tools=tools,
            system_prompt=prompt_template_string
        )

        response = react_agent.invoke(
            {"messages": [{"role": "user", "content": query}]}
        )

        print("\n\n\nACTUAL RESPONSE WITH TOOLS\n\n\n", response)

        return response["messages"][-1].content

    def deploy_agent(self):
        iface = gr.Interface(
            fn=self.react_agent_with_tools,
            inputs=gr.Textbox(
                label="Ask a question to my Digital Twin",
                placeholder="e.g., What are your technical skills?",
                lines=2
            ),
            outputs=gr.Textbox(label="Response", lines=10),
            title="My Digital Twin",
            description="This AI Agent has access to my resume. And acts my digital twin.",
            examples=[
                ["Tell me about yourself"],
                ["Tell me about your experience"],
                ["What projects have you worked on?"]
            ]
        )

        iface.launch(share=True)
        
    

if __name__ == "__main__":
    ai_agent = AiAgent()

    # 1. RUN THIS FIRST FOR RAG TO WORK
    # ai_agent.process_pdf("./hackathon/resume.pdf")

    # 2. Deploy the AI Agent -> Have students share their public URL ;)
    ai_agent.deploy_agent()