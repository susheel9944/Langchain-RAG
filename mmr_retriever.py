from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

load_dotenv()

model =  ChatOpenAI(
     model="gpt-4o-mini",
     temperature=0.7
)

docs = [
    Document(page_content="LangChain makes it easy to work with LLMs."),
    Document(page_content="LangChain is used to build LLM based applications."),
    Document(page_content="Chroma is used to store and search document embeddings."),
    Document(page_content="Embeddings are vector representations of text."),
    Document(page_content="MMR helps you get diverse results when doing similarity search."),
    Document(page_content="LangChain supports Chroma, FAISS, Pinecone, and more."),
]

#initialize OpenAI Embedding
embedding_model = OpenAIEmbeddings()

# Create the FAISS vector store from documents
vectoreStore = FAISS.from_documents(
    documents=docs,
    embedding=embedding_model
)

# Enable MMR in the Retriever
retriever = vectoreStore.as_retriever(
    search_type="mmr", #mmr enabling
    search_kwargs = {"k" : 3, "lambda_mult":0.5} #k top result, lambda_mult = releveance diversity balance
)

query = "What is langchain?"
results = retriever.invoke(query)

for i, doc in enumerate(results):
    print(f"\n--- result {i+1} ---")
    print(doc.page_content)

