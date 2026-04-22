import streamlit as st
import json
import random
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# load json data
with open("intents.json", "r", encoding="utf-8") as file:
    data = json.load(file)

# prepare patterns and responses
patterns = []
responses = []

for intent in data["intents"] :
    for pattern in intent["patterns"] :
        patterns.append(pattern)
        responses.append(intent["responses"])

# convert patterns to embedding
patterns_embedding = model.encode(patterns)

# page title
st.title("🎓 Guruskull Smart Chatbot")

# memory
if "messages" not in st.session_state :
    st.session_state.messages = []

# show old chat
for message in st.session_state.messages :
    with st.chat_message(message["role"]) :
        st.write(message["content"])

# chat input
user_input = st.chat_input("Ask something...")

if user_input :

    # show/store user input
    st.session_state.messages.append({"role":"user", "content":user_input})

    # user_embedding 
    user_embedding = model.encode([user_input])

    # similarity
    similarity = cosine_similarity(user_embedding, patterns_embedding)

    best_index = similarity.argmax()
    score = similarity[0][best_index]

    if score < 0.5 :
        bot_response = "Sorry, I didn't understand. Please ask about fees, timing, courses etc."
    else :
        bot_response = random.choice(responses[best_index])

    # store bot response
    st.session_state.messages.append({"role":"assistant", "content":bot_response})

    # show new messages
    with st.chat_message("user") :
        st.write(user_input)

    with st.chat_message("assistant") :
        st.write(bot_response)