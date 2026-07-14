# import required packages
import numpy as np
import cv2

# read an image
image = cv2.imread('./messi.jpg')

# get the image details
print(f"type of image      = {type(image)}")
print(f"no of dimensions   = {image.ndim}")
print(f"shape of the image = {image.shape}")
print(f"memory required    = {image.nbytes}bytes")
print(f"memory required    = {image.nbytes/ (1024 * 1024)}MB")

# opencv reads the image using BGR standard

(height, width, channels) = image.shape
print(f"width x height    = {width}x{height}")
# print(image)