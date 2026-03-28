from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings, ChatOllama
from typing import List, TypedDict
from langgraph.graph import START, StateGraph

# Step 1: Load Documents from URL
urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

loader = UnstructuredURLLoader(urls=urls)
docs = loader.load()

# Step 2: Split Documents for Better Chunking
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=250)
chunks = text_splitter.split_documents(docs)

# Step 3: Initialize Optimized Embeddings (Nomic Multimodal)
embedding_model = OllamaEmbeddings(model="DC1LEX/nomic-embed-text-v1.5-multimodal:latest")

# Step 4: Store in ChromaDB for Fast Vector Search
vectorstore = Chroma.from_documents(documents=chunks, embedding=embedding_model)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})

# Step 5: Load Kimi K2.5 with ChatOllama
llm = ChatOllama(model="kimi-k2.5:cloud", temperature=0)

# Step 6: Define State for RAG System
class State(TypedDict):
    question: str
    context: List[str]
    answer: str

# Step 7: Define Structured Prompt using ChatPromptTemplate
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an AI assistant providing accurate answers based on the provided context.\n\nContext:\n{context}"),
    ("human", "{question}")
])

# Step 8: Define StateGraph Workflow

# Retrieval Step
def retrieve(state: State):
    retrieved_docs = retriever.invoke(state["question"])
    return {"context": [doc.page_content for doc in retrieved_docs]}

# Generation Step
def generate(state: State):
    context_text = "\n\n".join(state["context"])
    messages = prompt.invoke({"question": state["question"], "context": context_text})
    
    response = llm.invoke(messages)
    return {"answer": response.content}

# Step 9: Build LangGraph StateGraph
graph_builder = StateGraph(State).add_sequence([retrieve, generate])
graph_builder.add_edge(START, "retrieve")
graph = graph_builder.compile()

# Step 10: Run Query Using StateGraph
query = "What is a StateGraph and how does state work in LangGraph?"
response = graph.invoke({"question": query})

# Print the Answer
print("\n🔹 **RAG Response:**\n")
print(response["answer"])

# Step 11: RAGAS Evaluation
if __name__ == "__main__":
    import pandas as pd
    import warnings
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    )
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    warnings.filterwarnings("ignore", category=DeprecationWarning)

    # Wrap models for Ragas compatibility
    ragas_llm = LangchainLLMWrapper(llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(embedding_model)

     # Step 2: Define your test evaluation dataset
    eval_questions = [
        "What are agents?"
        "What are five types of adversarial attacks?"
    ]

    eval_ground_truths = [
        "Agents refer to autonomous entities, particularly in the context of artificial intelligence, that can "
        "perceive their environment, make decisions, and take actions to achieve specific goals. In the documents, "
        "agents can be powered by large language models (LLMs) and possess features like memory, "
        "planning, and reflection to enhance their behavior and interaction. They are often designed to simulate "
        "human-like behavior or solve complex problems in various applications."

        "Five types of adversarial attacks are (1) Token manipulation, (2) Gradient based attack, "
        "(3) Jailbreak prompting, (4) Human red-teaming, (5) Model red-teaming."
    ]

    answers = []
    contexts = []

    print("\nRunning pipeline to collect answers and contexts for evaluation...")
    for q in eval_questions:
        response = graph.invoke({"question": q})
        answers.append(response["answer"])
        contexts.append(response["context"])

    
    data = {
        "user_input": eval_questions,             
        "response": answers,                      
        "retrieved_contexts": contexts,           
        "reference": eval_ground_truths          
    }

    dataset = Dataset.from_dict(data)

    print("Evaluating with Ragas (using cloud LLM as judge)...")
    result = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ],
        llm=ragas_llm,
        embeddings=ragas_embeddings
    )

    print("\n🔹 **RAGAS Evaluation Scores:**")
    print(result)

    df_results = result.to_pandas()

    if "user_input" in df_results.columns:
        print("\n🔹 **Detailed Question Breakdown:**")
        print(df_results[["user_input", "faithfulness", "answer_relevancy", "context_precision", "context_recall"]])
        
        # Save to CSV for reporting
        df_results.to_csv("ragas_evaluation_results.csv", index=False)
        print("\n✅ Results saved to 'ragas_evaluation_results.csv'")
    else:
        print("\n⚠️ **Evaluation failed.** Raw output:", df_results)
















# from langchain_community.document_loaders import UnstructuredURLLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_chroma import Chroma
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_ollama import OllamaEmbeddings, ChatOllama
# from typing import List, TypedDict
# from langgraph.graph import START, StateGraph

# # Step 1: Load Documents from URL
# urls = ['https://langchain-ai.github.io/langgraph/tutorials/introduction/',
#         'https://www.langchain.com/',
#         'https://www.langchain.com/langgraph']
# loader = UnstructuredURLLoader(urls=urls)
# docs = loader.load()

# # Step 2: Split Documents for Better Chunking
# text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=250)
# chunks = text_splitter.split_documents(docs)

# # Step 3: Initialize Optimized Embeddings (Ollama's Large Embeddings)
# embedding_model = OllamaEmbeddings(model="DC1LEX/nomic-embed-text-v1.5-multimodal:latest")

# # Step 4: Store in ChromaDB for Fast Vector Search
# vectorstore = Chroma.from_documents(documents=chunks, embedding=embedding_model)
# retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})

# # Step 5: Load LLaMA 3.2 with ChatOllama (Better for instruction-tuned chat models)
# llm = ChatOllama(model="kimi-k2.5:cloud", temperature=0)

# # Step 6: Define State for RAG System
# class State(TypedDict):
#     question: str
#     context: List[str]
#     answer: str

# # Step 7: Define Structured Prompt using ChatPromptTemplate
# prompt = ChatPromptTemplate.from_messages([
#     ("system", "You are an AI assistant providing accurate answers based on the provided context.\n\nContext:\n{context}"),
#     ("human", "{question}")
# ])

# # Step 8: Define StateGraph Workflow

# # Retrieval Step
# def retrieve(state: State):
#     retrieved_docs = retriever.invoke(state["question"])
#     return {"context": [doc.page_content for doc in retrieved_docs]}

# # Generation Step
# def generate(state: State):
#     context_text = "\n\n".join(state["context"])
#     messages = prompt.invoke({"question": state["question"], "context": context_text})
    
#     # llm.invoke returns an AIMessage object when using ChatOllama
#     response = llm.invoke(messages)
#     return {"answer": response.content}

# # Step 9: Build LangGraph StateGraph
# graph_builder = StateGraph(State).add_sequence([retrieve, generate])
# graph_builder.add_edge(START, "retrieve")
# graph = graph_builder.compile()

# # Step 10: Run Query Using StateGraph
# query = "What is a StateGraph and how does state work in LangGraph?"
# response = graph.invoke({"question": query})

# # Print the Answer
# print("\n🔹 **Recent Updates in LangGraph:**\n")
# print(response["answer"])

# #step 11: RAGAS Evaluation
# if __name__ == "__main__":
#     import pandas as pd
#     import warnings
#     from datasets import Dataset
#     from ragas import evaluate
#     from ragas.metrics import (
#         faithfulness,
#         answer_relevancy,
#         context_precision,
#         context_recall
#     )
#     from ragas.llms import LangchainLLMWrapper
#     from ragas.embeddings import LangchainEmbeddingsWrapper

#     # Step 1: Wrap your Langchain Ollama models for RAGAS compatibility
#     ragas_llm = LangchainLLMWrapper(llm)
#     ragas_embeddings = LangchainEmbeddingsWrapper(embedding_model)

#     # Step 2: Define your test evaluation dataset
#     # (Replace with your own test questions and expected ground truths)
#     eval_questions = [
#         "What are the recent updates in LangGraph?",
#         "How does LangGraph manage state?"
#     ]

#     eval_ground_truths = [
#         "Recent updates in LangGraph include the v1 stability-focused release for the agent runtime, the introduction of node-level caching and deferred nodes, and enhanced context API support.",
#         "LangGraph manages state by utilizing a StateGraph, which dynamically updates a central state object (like a TypedDict) over time as information flows between nodes."
#     ]

#     answers = []
#     contexts = []

#     # Step 3: Run your LangGraph RAG pipeline on the test questions
#     print("Running pipeline to collect answers and contexts...")
#     for q in eval_questions:
#         # Use graph.invoke from your previous code
#         response = graph.invoke({"question": q})
        
#         answers.append(response["answer"])
#         # Context must be stored as a list of strings for Ragas
#         contexts.append(response["context"])

#     # Step 4: Prepare the Ragas dataset format
#     data = {
#         "question": eval_questions,
#         "answer": answers,
#         "contexts": contexts,
#         "ground_truth": eval_ground_truths
#     }

#     dataset = Dataset.from_dict(data)

#     # from ragas.run_config import RunConfig
#     # local_config = RunConfig(timeout=600, max_workers=1)

#     # Step 5: Evaluate the RAG pipeline using Ragas
#     print("Evaluating with Ragas (this may take a moment on local LLMs)...")
#     result = evaluate(
#         dataset=dataset,
#         metrics=[
#             faithfulness,
#             answer_relevancy,
#             context_precision,
#             context_recall
#         ],
#         llm=ragas_llm,
#         embeddings=ragas_embeddings,
#         # run_config=local_config,
#         # raise_exceptions=False 
#     )

#     # Step 6: Print Evaluation Scores
#     print("\n🔹 **RAGAS Evaluation Scores:**")
#     print(result)

#     # Convert to Pandas DataFrame for a detailed per-question breakdown
#     df_results = result.to_pandas()
#     # print("\n🔹 **Detailed Question Breakdown:**")
#     # print(df_results[["question", "faithfulness", "answer_relevancy", "context_precision", "context_recall"]])

#         # Convert to Pandas DataFrame safely
#     df_results = result.to_pandas()

#     # Fixed: Check for the new 'user_input' column name instead of 'question'
#     if "user_input" in df_results.columns:
#         print("\n🔹 **Detailed Question Breakdown:**")
#         # Fixed: Print the new Ragas column names
#         print(df_results[["user_input", "faithfulness", "answer_relevancy", "context_precision", "context_recall"]])
#     else:
#         print("\n⚠️ **Evaluation failed.** Raw output:", df_results)