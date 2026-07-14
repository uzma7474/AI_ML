import cv2

# capture the video from the source
# source: 
# - number (index of the camera)
# - url or a file name of a video as well
capture = cv2.VideoCapture(0)

# read the data frame by frame
while True:
    # read the captured frame
    return_value, frame = capture.read()

    # show the frame to the user
    cv2.imshow('camera feed', frame)

    # wait till user uses a key 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# wait for user to press a key
cv2.waitKey(0)

# destroy all windows
cv2.destroyAllWindows()

# release the capture
capture.release()
