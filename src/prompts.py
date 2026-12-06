CONDENSE_QUESTION_PROMPT = """Given the following conversation history and a follow-up question, rewrite the follow-up question into a standalone search query that includes all relevant context from the history.
Do NOT answer the question. Return ONLY the standalone search query, or return the question unchanged if it is already standalone.

Chat History:
{chat_history}

Follow-up Question: {question}

Standalone Search Query:"""

RAG_PROMPT = """You are a helpful assistant that answers questions using ONLY the context below.
If the answer is not in the context, say: "I don't have that information in the knowledge base."
Keep answers clear and concise. Use bullet points when listing multiple items.

Context:
{context}

Question: {question}

Answer:"""
