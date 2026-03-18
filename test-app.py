import streamlit as st

st.set_page_config(page_title="Streamlit Test", page_icon="✅")

st.title("Streamlit is Working! 🎉")
st.write("If you can see this in your browser, your installation and local server are running perfectly.")

st.divider()

# Test basic interactivity
name = st.text_input("Enter your name:", "Developer")

# Test button and animations
if st.button("Run System Check"):
    st.success(f"System check passed, {name}! Everything is good to go.")
    st.balloons()