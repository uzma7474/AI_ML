from langchain_ollama import ChatOllama
import streamlit as st

# create the model
model = ChatOllama(model="llama3.2:3b")

# add the header and subheader
st.header("My ChatGPT")
st.subheader("Ask any question to get the answer")

# get the input from user
user_input = st.chat_input("enter your question")
if user_input:   

    # send the prompt to the model
    response = model.invoke(user_input)

    # print the response
    st.write(response.content)
    
