"""Turn a long message into one short question before searching.

People write "Hello, my son is 5, last week his doctor said..." and the one line that matters is
lost among the rest. Short questions skip this step, so they cost no extra model call.
"""

from .llm import LLMUnavailable

LONG_MESSAGE_WORDS = 25

REWRITE_PROMPT = """You turn a long message sent to a health library into the one short question \
the person wants answered. You are not talking to the person, so never ask them anything back.

Message: Hello, my name is Ana. My father is 71 and was told last month that he has gout. He is in \
pain most nights. His neighbour says cherries help. What can we do for him? Thanks
Question: What are the treatments for gout?

Message: My cousin and her mother both have Marfan syndrome. I am planning a family and I am \
worried. Is there a chance my children could get it too?
Question: How is Marfan syndrome inherited?

Message: I have been on lisinopril for two years and since the spring I cough all day. My doctor \
says it is an allergy but I am not so sure
Question: Is cough a side effect of lisinopril?

Copy the name of the disease, symptom or drug exactly as the message writes it. Never add a \
diagnosis. Reply with the question only."""


def shorten(message: str, llm) -> str:
    """The short question, or the message unchanged when it is short or the model fails."""
    if len(message.split()) <= LONG_MESSAGE_WORDS:
        return message
    try:
        reply = llm.complete(REWRITE_PROMPT, f"Message: {message}\nQuestion:", max_tokens=60)
    except LLMUnavailable:
        return message
    question = (
        reply.strip().splitlines()[0].removeprefix("Question:").strip(" \"'")
        if reply.strip()
        else ""
    )
    # Anything that is not a short question is a misfire, and the original is safer.
    return question if 2 < len(question.split()) <= 40 else message
