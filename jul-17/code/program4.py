from ultralytics import YOLO
import cv2
import streamlit as st
from PIL import Image

# load the YOLO model
model = YOLO("yolo26n.pt")

# set the tab title
st.set_page_config(page_title="Object Detection")

# set the page header
st.header("Object Detection")
st.subheader("Upload an image for object detection")

# get the input image from user
file = st.file_uploader(label="Upload a file", type=['png', 'jpg', 'jpeg', 'webp'])

# check if user has uploaded any file 
if file is None:
    st.error("Please upload a file for object detection")
else:

    # convert the raw file to an image
    image = Image.open(file).convert("RGB")

    # divit the page into 2 columns
    col1, col2 = st.columns(2)

    # column 1 contents
    with col1:
        # render the original image
        st.image(image=image, caption="original image", clamp=True)

    # column 2 contents
    with col2:
        with st.spinner("detecting objects..."):

            # pass the image to the model
            results = model(image)

            # get the first result
            result = results[0]

            # get the annotated image
            annotated_image = result.plot()

            # render the annotated image
            st.image(image=annotated_image, caption="detected objects", clamp=True)
