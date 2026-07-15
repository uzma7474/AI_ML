import numpy as np
import cv2

# load the image
image = cv2.imread('cat.jpg')

def convert_image_to_grayscale():
    # convert to grayscale
    image_grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cv2.imshow('cat-grayscale', image_grayscale)

def resize_image():
    # resize the image to 100x100 resolution
    image_resized = cv2.resize(image, (100, 100))
    cv2.imshow('cat-resized', image_resized)

def sharpen_image():
    # kernel (matrix) used to sharpen the image
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    # sharpen the image using a kernel (matrix used to perform a required operation)
    image_sharpend = cv2.filter2D(image, -1, kernel)
    cv2.imshow('cat-sharpened', image_sharpend)

def emboss_image():
    # embossing kernel
    kernel = np.array([
        [-5, -1, 0],
        [-1, 1, 1],
        [0, 1, 5]
    ], dtype=np.float32)

    # convert to grayscale
    image_grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cv2.imshow('cat-grayscale', image_grayscale)
    print(image_grayscale)

    # emboss the image using a kernel
    image_embossed = cv2.filter2D(image_grayscale, -1, kernel)
    cv2.imshow('cat-embossed', image_embossed)

def blurr_image():
    # blurr kernel
    # kernel = np.array([
    #     [0.0625, 0.125, 0.0625],
    #     [0.125, 0.25, 0.125],
    #     [0.0625, 0.125, 0.0625]
    # ], dtype=np.float32)
    kernel = np.array([
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1]
    ], dtype=np.float32)/9

    # convert to grayscale
    image_grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cv2.imshow('cat-grayscale', image_grayscale)

    # blurr the image using a kernel
    image_blurr = cv2.filter2D(image_grayscale, -1, kernel)
    cv2.imshow('cat-blurred', image_blurr)

def detect_edge():
    # edge detection kernel
    kernel = np.array([
        [-1, -1, -1],
        [-1, 8, -1],
        [-1, -1, -1]
    ], dtype=np.float32)

    # convert to grayscale
    image_grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cv2.imshow('cat-grayscale', image_grayscale)

    # blurr the image using a kernel
    image_edge_detected = cv2.filter2D(image_grayscale, -1, kernel)
    cv2.imshow('cat-edge-detected', image_edge_detected)

# show the original image
cv2.imshow('cat-original', image)

# convert_image_to_grayscale()
# resize_image()
# sharpen_image()
emboss_image()
# blurr_image()
# detect_edge()

# wait for user to press a key
cv2.waitKey(0)

# destroy all the windows
cv2.destroyAllWindows()