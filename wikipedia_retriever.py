from langchain_community.retrievers import WikipediaRetriever
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model =  ChatOpenAI(
     model="gpt-4o-mini",
     temperature=0.7
)

# initialize the retriever (optional: set language and top_k)
retriever = WikipediaRetriever(top_k_results=2, lang='en')

#define query
query = "the geopolitical history of india and pakistan from the perspective of a chinese"

#Get relavant Wikipedia document
docs = retriever.invoke(query)

for i, doc in enumerate(docs):
    print(f"\n--- Result {i+1} ---")
    print(f"Content:\n{doc.page_content}...") #Truncate for display

#print(docs)