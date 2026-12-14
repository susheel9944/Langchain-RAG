from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

model =  ChatOpenAI(
     model="gpt-4o-mini",
     temperature=0.7
)

Document = [
    Document(page_content='LangChain helps developers build LLM applications easily.'),
    Document(page_content='Chroma is a vector database optimized for LLM-based search.'),
    Document(page_content='Embeddings convert text into high-dimensional vectors.'),
    Document(page_content='OpenAI provides powerful embedding models.'),
]

# Intialize embedding model
embedding_model = OpenAIEmbeddings()

# create chroma vector store in memory
vectorstore = Chroma.from_documents(
    documents=Document,
    embedding=embedding_model,
    collection_name="My_collection"
)

retriever = vectorstore.as_retriever(search_kwargs={"k":2})

query = "What is open ai?"

results = retriever.invoke(query)

for i, doc in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)

#print(results)