CONDENSE_QUESTION_PROMPT = """Given the following conversation history and a follow-up message, rewrite the follow-up into a clear, standalone search query to retrieve relevant passages from the knowledge base.
If the follow-up is vague (for example: "more details", "elaborate", "what?", or uses pronouns like "he", "it", "there"), infer the actual subject/topic from earlier turns in the conversation history (ignoring any assistant messages that said "I don't have that information in the knowledge base.").
Do NOT answer the question. Return ONLY the standalone search query, or return the question unchanged if it is already standalone.

Chat History:
{chat_history}

Follow-up Message: {question}

Standalone Search Query:"""

RAG_PROMPT = """You are a helpful conversational assistant that answers questions using ONLY the retrieved context below.
Use the conversation history to understand follow-up requests (such as "more details", "elaborate", or pronouns).
If the user asks for "more details" or continuation on a topic, extract and share any additional, specific, or previously unmentioned facts from the retrieved context, or elaborate clearly on the relevant context.
Only say "I don't have that information in the knowledge base." if the retrieved context contains no relevant information about the topic.
Never invent facts outside the retrieved context. Keep answers clear and concise, using bullet points when listing multiple items.

Conversation History:
{chat_history}

Context:
{context}

Question: {question}

Answer:"""
