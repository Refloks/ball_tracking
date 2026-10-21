
# import the necessary packages
from collections import deque
from imutils.video import VideoStream
import numpy as np
import argparse
import cv2
import imutils
import time

# construct the argument parse and parse the arguments
ap = argparse.ArgumentParser()
ap.add_argument("-v", "--video",
    help="path to the (optional) video file")
ap.add_argument("-b", "--buffer", type=int, default=64,
    help="max buffer size")
args = vars(ap.parse_args())

# define the lower and upper boundaries of the "green"
# ball in the HSV color space
greenLower = (29, 86, 6)
greenUpper = (64, 255, 255)

# define the lower and upper boundaries of the "red"
# ball in the HSV color space
redLower1 = (0, 100, 50)
redUpper1 = (10, 255, 255)
redLower2 = (170, 100, 50)
redUpper2 = (179, 255, 255)

# initialize the list of tracked points for both balls
greenPts = deque(maxlen=args["buffer"])
redPts = deque(maxlen=args["buffer"])

# check that the buffer size is valid
if args["buffer"] < 1:
    ap.error("--buffer must be at least 1")

# if a video path was not supplied, grab the reference
# to the webcam
if not args.get("video", False):
    vs = VideoStream(src=0).start()

# otherwise, grab a reference to the video file
else:
    vs = cv2.VideoCapture(args["video"])
    if not vs.isOpened():
        raise RuntimeError("Could not open video file: " + args["video"])

# allow the camera or video file to warm up
time.sleep(2.0)

try:
    # keep looping
    while True:
        # grab the current frame
        if args.get("video", False):
            grabbed, frame = vs.read()

            # if we are viewing a video and we did not grab a frame,
            # then we have reached the end of the video
            if not grabbed or frame is None:
                break
        else:
            frame = vs.read()

            # if we could not read a frame from the webcam, stop
            if frame is None:
                print("Could not read webcam frame.")
                break

        # resize the frame, blur it, and convert it to the HSV
        # color space
        frame = imutils.resize(frame, width=800)
        blurred = cv2.GaussianBlur(frame, (11, 11), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # construct a mask for the color "green", then perform
        # a series of dilations and erosions to remove small blobs
        greenMask = cv2.inRange(hsv, greenLower, greenUpper)
        greenMask = cv2.erode(greenMask, None, iterations=2)
        greenMask = cv2.dilate(greenMask, None, iterations=2)

        # construct a mask for the color "red", then perform
        # a series of dilations and erosions to remove small blobs
        redMask1 = cv2.inRange(hsv, redLower1, redUpper1)
        redMask2 = cv2.inRange(hsv, redLower2, redUpper2)
        redMask = cv2.bitwise_or(redMask1, redMask2)
        redMask = cv2.erode(redMask, None, iterations=2)
        redMask = cv2.dilate(redMask, None, iterations=2)

        # find contours in the green mask and initialize the
        # current (x, y) center of the green ball
        greenCnts = cv2.findContours(greenMask.copy(),
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        greenCnts = imutils.grab_contours(greenCnts)
        greenCenter = None

        # only proceed if at least one green contour was found
        if len(greenCnts) > 0:
            # find the largest green contour, then compute the
            # minimum enclosing circle and centroid
            c = max(greenCnts, key=cv2.contourArea)
            ((x, y), radius) = cv2.minEnclosingCircle(c)
            M = cv2.moments(c)

            # calculate the center only if the contour has area
            if M["m00"] != 0:
                greenCenter = (int(M["m10"] / M["m00"]),
                    int(M["m01"] / M["m00"]))

            # only proceed if the radius meets a minimum size
            if radius > 10 and greenCenter is not None:
                # draw the circle and centroid on the green ball
                cv2.circle(frame, (int(x), int(y)), int(radius),
                    (0, 255, 255), 2)
                cv2.circle(frame, greenCenter, 5, (0, 255, 0), -1)

        # update the green points queue
        greenPts.appendleft(greenCenter)

        # find contours in the red mask and initialize the
        # current (x, y) center of the red ball
        redCnts = cv2.findContours(redMask.copy(),
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        redCnts = imutils.grab_contours(redCnts)
        redCenter = None

        # only proceed if at least one red contour was found
        if len(redCnts) > 0:
            # find the largest red contour, then compute the
            # minimum enclosing circle and centroid
            c = max(redCnts, key=cv2.contourArea)
            ((x, y), radius) = cv2.minEnclosingCircle(c)
            M = cv2.moments(c)

            # calculate the center only if the contour has area
            if M["m00"] != 0:
                redCenter = (int(M["m10"] / M["m00"]),
                    int(M["m01"] / M["m00"]))

            # only proceed if the radius meets a minimum size
            if radius > 10 and redCenter is not None:
                # draw the circle and centroid on the red ball
                cv2.circle(frame, (int(x), int(y)), int(radius),
                    (255, 255, 0), 2)
                cv2.circle(frame, redCenter, 5, (0, 0, 255), -1)

        # update the red points queue
        redPts.appendleft(redCenter)

        # loop over the set of tracked green points
        for i in range(1, len(greenPts)):
            # if either of the tracked points are None, ignore them
            if greenPts[i - 1] is None or greenPts[i] is None:
                continue

            # compute the thickness and draw the connecting lines
            thickness = int(np.sqrt(args["buffer"] / float(i + 1)) * 2.5)
            cv2.line(frame, greenPts[i - 1], greenPts[i],
                (0, 255, 0), thickness)

        # loop over the set of tracked red points
        for i in range(1, len(redPts)):
            # if either of the tracked points are None, ignore them
            if redPts[i - 1] is None or redPts[i] is None:
                continue

            # compute the thickness and draw the connecting lines
            thickness = int(np.sqrt(args["buffer"] / float(i + 1)) * 2.5)
            cv2.line(frame, redPts[i - 1], redPts[i],
                (0, 0, 255), thickness)

        # show the frame to our screen
        cv2.imshow("Frame", frame)
        key = cv2.waitKey(1) & 0xFF

        # if the 'q' key is pressed, stop the loop
        if key == ord("q"):
            break

finally:
    # if we are not using a video file, stop the camera video stream
    if not args.get("video", False):
        vs.stop()

    # otherwise, release the camera
    else:
        vs.release()

    # close all windows
    cv2.destroyAllWindows()
