# import required packages
import numpy as np
import torch
import torch.nn as nn
import cv2
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
from torchvision import transforms


# select the device
device = ""
if torch.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print(f"using device = {device}")

# define the model
model = nn.Sequential(
    # add the convolution2d layer
    nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1, stride=1),

    # configure ReLu activation function
    nn.ReLU(),

    # add max pooling layer
    nn.MaxPool2d(kernel_size=2, stride=2),

    # add one more convolution layer
    nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1, stride=1),

    # configure ReLu activation function
    nn.ReLU(),

    # add max pooling layer
    nn.MaxPool2d(kernel_size=2, stride=2),
    
    # add the flatten layer
    nn.Flatten(),

    # add the hidden layer with 128 neurons
    nn.Linear(in_features=32*7*7, out_features=128),

    # add ReLu on the hidden layer
    nn.ReLU(),

    # add the output layer
    # since there are 10 digits the output layer will have 10 neurons
    nn.Linear(in_features=128, out_features=10)
)

# move the model to device
model = model.to(device)

# load the parameters into the model
model.load_state_dict(torch.load('./mnist_model.pth'))

# set the page title
st.set_page_config(page_title="Hand written digit recognition")

# add the page header
st.header("Hand written digit recognition")
st.write("Upload an image containing a handwritten digit")

# get an image input from user
file = st.file_uploader(label="Upload a file", type=['png', 'jpg', 'jpeg'])

# check of user has uploaded any file
if file is not None:
    
    # get the image from the raw file uplaoded by user
    image = Image.open(file).convert("L")
    
    # convert the pillow image to 3d array
    image = np.array(image)

    # show the image uploaded by user
    st.subheader("Uploaded image")
    st.image(image=image, clamp=True)

    # binarize the image
    return_value, binary_image = cv2.threshold(image, 150, 255, cv2.THRESH_BINARY_INV)

    # find the location of the digit in the image
    points = cv2.findNonZero(binary_image)

    # check if user has uploaded the right image which contains the digit
    if points is None:
        st.error("No digit found, please upload a right image")
    else:
        # find the bounding rect from the image
        x, y, w, h = cv2.boundingRect(points)

        # extract the digit 
        digit = binary_image[y:y+h, x:x+w]

        # get the size
        size = max(w, h)

        # make a square of sizexsize
        square = np.zeros((size, size), dtype=np.uint8)

        # find the x and y offset 
        x_offset = (size - w) // 2
        y_offset = (size - h) // 2

        # put the digit in the center part of the image
        square[y_offset: y_offset + h, x_offset: x_offset + w] = digit

        # resize the image to match model's requirement 28x28
        image_resized = cv2.resize(square, (28, 28))

        # create a transformer to transform image to tensor
        transformer = transforms.ToTensor()

        # convert the image to the tensor
        image = transformer(image_resized)
        
        # unsqueeze the image
        image = image.unsqueeze(0)

        # move the image to device
        image = image.to(device)

        with torch.no_grad():
            # pass the image to the model
            output = model(image)

            # find the actual class
            predicted_class = torch.argmax(output, dim=1).item()

            # show the user predicted class
            st.success(f"Predicted the digit = {predicted_class}")