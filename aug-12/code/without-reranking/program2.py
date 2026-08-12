import streamlit as st
import requests

# define the constants
URL = "http://localhost:5200"
IMAGE_URL = "https://image.tmdb.org/t/p/w500"

# set the page configuration
st.set_page_config(
    page_title="Movie QA",
    page_icon="🎦"
)

# create the header and subheader
st.header("RAG Application Client")
st.subheader("Find the answer to your movie related questions using RAG pipeline")

# get the input from user
query = st.text_input("Enter movie related any question")

# add a button to send the query to the server
button_send = st.button("Answer", type='primary')

# check if the button is clicked
if button_send:

    # check if query is non emtpy
    if len(query.strip()) == 0:

        # show warning to the user
        st.warning("Please enter the query first")
    else:

        with st.spinner("sending request -> tokenizing -> finding relevant documents -> generating context -> generating final result"):
            # send the POST API request to get the respose
            response = requests.post(
                url=f"{URL}/query", 
                json={"query": query},
                timeout=180
            )

        # raise the response status code
        response.raise_for_status()

        if response.status_code == 200:
            # get the response body
            payload = response.json()
            
            # print the response
            st.write(payload['result'])

            # create a section to show the documents used to generate the result
            st.subheader("Documents referred to generate response")

            for document in payload['documents']:
                # get the metadata
                metadata = document['metadata']
                print(metadata)

                # create 2 columns 
                col1, col2 = st.columns([1, 4])

                # show the image of the movie
                with col1:
                    st.image(f"{IMAGE_URL}{metadata['poster']}")

                # show the movie details
                with col2:
                    # show the movie title
                    st.markdown(f"""
                    - **Title**: {metadata['title']}
                    - **Director**: {metadata['director']}
                    - **Genres**: {metadata['genres']}
                    - **Keywords**: {metadata['keywords']}
                    - **Overview**: {metadata['overview']}
                    """)

                st.markdown('---')

        else:
            st.error("Error while communicating with the server")
