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

    # convert the RGB frame into grayscale
    frame_grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # detect edges on the frame
    frame_edges = cv2.Canny(frame, 100, 200)

    # show the frame to the user
    cv2.imshow('camera feed', frame)
    cv2.imshow('grascale camera feed', frame_grayscale)
    cv2.imshow('edge detected image', frame_edges)

    # wait till user uses a key 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# wait for user to press a key
cv2.waitKey(0)

# destroy all windows
cv2.destroyAllWindows()

# release the capture
capture.release()
