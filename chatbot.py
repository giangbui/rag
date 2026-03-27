import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Load biến môi trường (API Key)
load_dotenv()

# 2. Tải dữ liệu từ thư mục 'papers'
loader = DirectoryLoader(
    path="./papers",
    glob="**/*.pdf",
    loader_cls=UnstructuredFileLoader,
    show_progress=True,
    use_multithreading=True
)
docs = loader.load()

# 3. Chia nhỏ văn bản (Chunking)
# Sử dụng RecursiveCharacterTextSplitter để giữ ngữ cảnh tốt hơn
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200, 
    chunk_overlap=200,
    add_start_index=True,
    strip_whitespace=True
)
splits = text_splitter.split_documents(docs)

# 4. Khởi tạo Embedding Model và Vector Database
# Sử dụng model 'text-embedding-3-large' để có độ chính xác cao
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vector_store = FAISS.from_documents(
    documents=splits,
    embedding=embeddings,
    distance_strategy=DistanceStrategy.COSINE
)

# 5. Thiết lập bộ truy xuất (Retriever)
retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 5, "score_threshold": 0.2}
)

# 6. Thiết kế Prompt Template
template = """
Bạn là một trợ lý nghiên cứu nghiêm túc. Hãy trả lời câu hỏi dựa trên ngữ cảnh dưới đây.
Nếu không có câu trả lời trong ngữ cảnh, hãy nói 'Tôi không biết'. 
Không tự ý đoán hoặc dùng kiến thức bên ngoài.

Ngữ cảnh: {context}

Câu hỏi: {question}

Trả lời:
"""
prompt = ChatPromptTemplate.from_template(template)

# 7. Khởi tạo LLM (GPT-4o mini)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 8. Xây dựng RAG Chain
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 9. Thực thi truy vấn
question = input("Nhập câu hỏi của bạn: ")
answer = rag_chain.invoke(question)

print("\n--- TRẢ LỜI ---")
print(answer)