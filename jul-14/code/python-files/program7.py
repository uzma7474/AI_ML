import cv2

# read the image
image = cv2.imread('../messi.jpg')

# detect edges using canny algorithm
image_edges = cv2.Canny(image, 0, 250)

# show the image
cv2.imshow('messi', image)
cv2.imshow('messi-edge detection', image_edges)

# print the image info
print(f"ndim of original image      = {image.ndim}")
print(image)

print('-' * 80)

print(f"ndim of edge detected image = {image_edges.ndim}")
print(image_edges)

# wait for user to press a key
cv2.waitKey(0)

# destroy all windows
cv2.destroyAllWindows()