# =================================================================================================
# SECTION 1: Using OpenAI GPT-4o-mini with API Key
# =================================================================================================

# Import ChatOpenAI from langchain_openai for OpenAI integration
from langchain_openai import ChatOpenAI
# Import load_dotenv from dotenv to load environment variables
from dotenv import load_dotenv
# Import os module to access environment variables
import os

# Load environment variables from .env file
load_dotenv()

# Define a function to create and return an LLM instance with optional API key
def get_llm(api_key=None):
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7,
        max_tokens=1000,
        api_key=api_key or os.environ.get("OPENAI_API_KEY")
    )
    return llm

# Invoke the LLM with a question and print the response
response = get_llm().invoke("What is the capital of France?")
print(response.content)

# =================================================================================================
# SECTION 2: Using OpenAI GPT-4o-mini (Simpler Version)
# =================================================================================================

# Import ChatOpenAI from langchain_openai for OpenAI integration
from langchain_openai import ChatOpenAI
# Import load_dotenv from dotenv to load environment variables
from dotenv import load_dotenv
# Import os module to access environment variables
import os

# Load environment variables from .env file
load_dotenv()

# Create a ChatOpenAI instance with gpt-4o-mini model
llm = ChatOpenAI(model="gpt-4o-mini")

# Invoke the LLM with a question and print the response
response = llm.invoke("Explain AI simply")
print(response.content)

# =================================================================================================
# SECTION 3: Using Ollama with ChatOllama (Single Query)
# =================================================================================================

# Import ChatOllama from langchain_community for local LLM integration
from langchain_community.chat_models import ChatOllama

# Create a ChatOllama instance with mistral model and low temperature
llm = ChatOllama(model="mistral", temperature=0.1)

# Invoke the LLM with a question and print the response
response = llm.invoke("Please tell me how to make dal chawal")
print(response.content)

# =================================================================================================
# SECTION 4: Using Ollama with Basic LLM (Simple Chatbot)
# =================================================================================================

# Import Ollama from langchain_community.llms for local LLM integration
from langchain_community.llms import Ollama

# Create an Ollama instance with mistral model
llm = Ollama(model="mistral")

# Print startup message
print("Chatbot started (type 'exit' to stop)\n")

# Start an infinite loop for the chatbot interaction
while True:
    # Get user input from the console
    user_input = input("You: ")
    # Check if user wants to exit the chat
    if user_input.lower() == "exit":
        break
    # Invoke the LLM with the user input
    response = llm.invoke(user_input)
    # Print the AI's response
    print("Bot:", response)

# =================================================================================================
# SECTION 5: Using Ollama with ChatOllama and Prompt Template (Advanced Chatbot)
# =================================================================================================

# Import ChatOllama from langchain_community for local LLM integration
from langchain_community.chat_models import ChatOllama
# Import ChatPromptTemplate from langchain_core for creating structured prompts
from langchain_core.prompts import ChatPromptTemplate

# Initialize the ChatOllama LLM with mistral model and max_tokens limit
llm = ChatOllama(model="mistral", max_tokens=500)

# Define the prompt template with system and human messages
prompt = ChatPromptTemplate.from_messages([
    # System message defines the AI's behavior and response format
    ("system", "You are a helpful assistant. For greetings like 'hi', 'hello', 'how are you', respond naturally and briefly in 1-2 sentences. Only use structured format (description, bullet points, examples, real-world applications) for specific questions about topics, concepts, or explanations."),
    # Human message placeholder for user input
    ("human", "{input}")
])

# Create a chain by combining the prompt with the LLM using the pipe operator
chain = prompt | llm

# Start an infinite loop for the chatbot interaction
while True:
    # Get user input from the console
    user_input = input("You: ")
    # Check if user wants to exit the chat
    if user_input.lower() == "exit":
        break
    # Invoke the chain with the user input
    response = chain.invoke({"input": user_input})
    # Print the AI's response content
    print("Bot:", response.content)

# =================================================================================================
# HOW TO RUN THIS FILE
# =================================================================================================
#
# To run specific sections, comment out the other sections you don't want to execute.
#
# SECTION 1 & 2 (OpenAI):
#   1. Install dependencies: pip install langchain-openai python-dotenv
#   2. Set OPENAI_API_KEY in .env file
#   3. Run: python3 llm.py
#
# SECTION 3, 4, 5 (Ollama):
#   1. Install Ollama: https://ollama.ai/
#   2. Pull mistral model: ollama pull mistral
#   3. Install dependencies: pip install langchain-community langchain-core
#   4. Run: python3 llm.py
#
# To run only one section:
#   - Comment out all other sections with #
#   - Uncomment the section you want to run
#   - Execute: python3 llm.py
#

