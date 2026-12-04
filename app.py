import streamlit as st
from transformers import pipeline

st.set_page_config(
    page_title="Auto Complete Text Model",

)

st.title("GPT-2 Text Generator ")
st.write("Enter a Sentence let AI generate Text for you...")

@st.cache_resource
def load_model():
    return pipeline("text-generation", model="gpt2")

model=load_model()

user_input=st.text_area("Enter your starting text :")

if st.button("Generate Text"):
    if user_input:
        with st.spinner("Generating Text......"):
            result = model(
                user_input,
                max_length=200,
                num_return_sequences=1,
                pad_token_id=50256
            )

            st.subheader("Generated Text....")
            st.write(result[0]["generated_text"])
    else:
        st.warning("Please Enter some Text")