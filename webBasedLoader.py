from langchain_community.document_loaders import WebBaseLoader
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model =  ChatOpenAI(
     model="gpt-4o-mini",
     temperature=0.7
)

prompt = PromptTemplate(
    template='Answer the following question \n {question} from the following text - \n {text}',
    input_variables=['question','text']
)


parser = StrOutputParser()



url ='https://www.flipkart.com/apple-macbook-air-m5-2026-m5-16-gb-512-gb-ssd-tahoe-mdhh4hn-a/p/itm5a19d35343c46?pid=COMHZQX48T78QSFH&lid=LSTCOMHZQX48T78QSFHBWJIEQ&marketplace=FLIPKART&q=macbook&store=6bo%2Fb5g&spotlightTagId=default_BestsellerId_6bo%2Fb5g&srno=s_1_1&otracker=search&otracker1=search&fm=Search&iid=9d88b4d2-fe1d-4308-985a-d4b128a5d095.COMHZQX48T78QSFH.SEARCH&ppt=sp&ppn=sp&ssid=5puq1qw0nk0000001797061310618&qH=864faee128623e2f&ov_redirect=true'

loader = WebBaseLoader(url)

docs = loader.load()

chain = prompt | model | parser

result = chain.invoke({'question':'what is the color of this product', 'text':docs[0].page_content})

print(result)
