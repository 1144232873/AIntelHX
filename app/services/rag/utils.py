Retrievals = {
    # "milvus_vectorstore": MilvusVectorstoreRetrieverService,
    # "vectorstore": VectorstoreRetrieverService,
    # "ensemble": EnsembleRetrieverService,
}


def get_Retriever(rtr_type: str = "vectorstore"):
    return Retrievals[rtr_type]
