# install the ultralytics package
# pip install ultralytics

# import required packages
from ultralytics import YOLO
import cv2

# create the YOLO object and download the required pre-trained model
model = YOLO("yolo26n.pt")

# load the test image
image_path = "./test.webp"

# load opencv image
image = cv2.imread(image_path)

# pass the image to the model and get the objects identified
results = model(image_path)

# get the first result
result = results[0]

# find the bounding rectangles of the detected objects
for box in result.boxes:

    # get the box or class id
    class_id = int(box.cls[0])

    # get the class name
    class_name = model.names[class_id]

    # get the confidence of detected object
    confidence = float(box.conf[0])
    print(f"class_id = {class_id}, class_name = {class_name}, confidence = {confidence:.2f}")

# render the detected objects from the image 
annotated_image = result.plot()

# show the rendered image to the user
cv2.imshow("original image", image)
cv2.imshow("objects detected", annotated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

