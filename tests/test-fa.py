
# 在LangChain中加载文本文档
def load_text_document():
    from langchain.document_loaders import TextLoader
    # Load a text document
    loader = TextLoader("sample.txt")
    documents = loader.load()
    print(documents[0].page_content)


def load_pdf_document():
    from langchain_community.document_loaders import PyPDFLoader
    # Load a text document
    loader = PyPDFLoader("/root/Downloads/pdf-file-400m/1453316.pdf")
    documents = loader.load()
    print(documents[0].page_content)


if __name__ == '__main__':
    load_pdf_document()
