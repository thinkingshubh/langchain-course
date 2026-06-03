import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    print("Hello from langchain-course!")
    information = """      
Elon Musk cofounded seven companies, including electric car maker Tesla, rocket producer SpaceX and artificial intelligence startup xAI.
He owns about 12 percent of Tesla, which he first backed in 2004, and which he's led as CEO since 2008. He also owns options to acquire another 8%.
Musk led a group that bought Twitter for $44 billion in 2022. He merged it with xAI in 2025 in deal that valued the combined company at $113 billion (net of debt).
SpaceX, founded in 2002, acquired xAI in February 2026 in a deal that valued the combined company at $1.25 trillion. Musk owns a nearly 40 percent stake.
Musk also founded tunneling startup The Boring Company and brain implant outfit Neuralink. The two startups have raised around $2 billion from private investors combined.

"""
    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. Two interesting facts about them
"""

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    llm = ChatOpenAI(temperature=0, model="gpt-5")
    #llm = ChatOllama(temperature=0, model="gemma3:270m")
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})
    print(response.content)


if __name__ == "__main__":
    main()
