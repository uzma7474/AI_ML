import cv2

image = cv2.imread('./messi.jpg')

# convert the RGB image to Gray Scale
image_grascale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

cv2.imshow('messi-original', image)
cv2.imshow('messi-grayscale', image_grascale)

print(f"shape of original       = {image.shape}")
print(f"# dimension of original = {image.ndim}")
print(image)
print('-' * 80)

print(f"shape of grayscale       = {image_grascale.shape}")
print(f"# dimesions of grayscale = {image_grascale.ndim}")
print(image_grascale)

cv2.waitKey(0)
cv2.destroyAllWindows()