import argparse
import sys

import os

print(os.getenv("GOOGLE_API_KEY"))

def main():
    print("Welcome to the AI Agent application")
    print("1. Run Hackathon Solution (Digital Twin Agent with Resume/Scholarship info)")
    print("2. Run General AI Agent (Web Search & Weather)")
    print("3. Run RAG Chat")
    print("4. Test Base LLM")
    
    try:
        choice = input("\nEnter your choice (1-4): ")
    except KeyboardInterrupt:
        print("\nExiting.")
        sys.exit(0)

    if choice == '1':
        print("\nStarting Hackathon Solution...")
        from hackathon_solution import AiAgent
        agent = AiAgent()
        
   
        agent.deploy_agent()

    elif choice == '2':
        print("\nStarting General AI Agent...")
        from agent import AIAgent
        agent = AIAgent()
        agent.deploy_agent()

    elif choice == '3':
        print("\nStarting RAG Chat...")
        from rag import RAGChainChat
        rag = RAGChainChat()
        
        print("Processing Data from PDF...")
        try:
            rag.process_data("./scholarship_info.pdf")
        except FileNotFoundError:
            print("scholarship_info.pdf not found. Make sure it is in the same directory.")
            sys.exit(1)
            
        print("Data processed successfully.")
        
        while True:
            try:
                query = input("\nAsk a question (or 'quit' to exit): ")
                if query.lower() in ['quit', 'exit', 'q']:
                    break
                if not query.strip():
                    continue
                response = rag.rag_chain_chat(query)
                print("\nResponse:", response)
            except KeyboardInterrupt:
                break
                
    elif choice == '4':
        print("\nTesting Base LLM...")
        from llm import GroqLLM
        llm = GroqLLM()
        
        while True:
            try:
                query = input("\nAsk the LLM (or 'quit' to exit): ")
                if query.lower() in ['quit', 'exit', 'q']:
                    break
                if not query.strip():
                    continue
                response = llm.run_llm(query)
                print("\nResponse:\n", response)
            except KeyboardInterrupt:
                break
                
    else:
        print("Invalid choice.")

if __name__ == "__main__":
    main()
