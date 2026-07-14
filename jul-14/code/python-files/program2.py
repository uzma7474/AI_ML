import cv2

# read the image
image = cv2.imread('./messi.jpg')

# show the image
cv2.imshow('messi', image)

# wait for user to press a key
cv2.waitKey(0)

# destroy all windows
cv2.destroyAllWindows()