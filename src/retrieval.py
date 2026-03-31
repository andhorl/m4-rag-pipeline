from langchain_classic.chains import RetrievalQA
from langchain_openai import ChatOpenAI

def prepare_chain(vectorstore):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff"
    )
    return qa_chain

def ask_question(qa_chain, query):
    result = qa_chain.invoke({"query": query})
    return result["result"]