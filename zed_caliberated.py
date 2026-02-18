import sys
import numpy as np
import cv2
import pyzed.sl as sl

SVO_PATH = "C:\\Users\\Ali Ahmed\\OneDrive - Alexandria National University\\Desktop\\Mate2026\\vision_2026_Tasks\\jetson_recordings\\rec\\rec2\\underwater_20260208_180705.svo"
BOARD_DIMS = (8, 6) # Number of INNER corners (rows, columns)
SQUARE_SIZE = 0.030 # Size of one square in meters (e.g. 3cm = 0.030)
OUTPUT_FILE = "underwater_calibration.yml"

def main():
    # 1. Open the SVO file
    zed = sl.Camera()
    init_params = sl.InitParameters()
    init_params.set_from_svo_file(SVO_PATH)
    init_params.svo_real_time_mode = False 
    
    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"Failed to open SVO: {err}")
        return
    
    # Prepare object points (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
    objp = np.zeros((BOARD_DIMS[0] * BOARD_DIMS[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:BOARD_DIMS[0], 0:BOARD_DIMS[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE

    # Arrays to store object points and image points from all the images.
    objpoints = [] # 3d point in real world space
    imgpoints_L = [] # 2d points in image plane.
    imgpoints_R = [] 

    image_left = sl.Mat()
    image_right = sl.Mat()
    runtime_params = sl.RuntimeParameters()

    print("Processing SVO frames... this may take a while.")
    
    frame_count = 0
    valid_frames = 0
    
    # Process every 10th frame to avoid duplicate data and speed up
    while zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
        frame_count += 1
        if frame_count % 15 != 0: 
            continue

        zed.retrieve_image(image_left, sl.VIEW.LEFT)
        zed.retrieve_image(image_right, sl.VIEW.RIGHT)

        # Convert to standard OpenCV format
        imgL = image_left.get_data()[:,:,:3] # Drop Alpha channel
        imgL = np.ascontiguousarray(imgL)
        imgR = image_right.get_data()[:,:,:3]
        imgR = np.ascontiguousarray(imgR)
        
        grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

        # Find chess board corners
        retL, cornersL = cv2.findChessboardCorners(grayL, BOARD_DIMS, None)
        retR, cornersR = cv2.findChessboardCorners(grayR, BOARD_DIMS, None)

        # If found in both eyes, add to list
        if retL and retR:
            objpoints.append(objp)
            
            # Refine corner locations for better accuracy
            cornersL2 = cv2.cornerSubPix(grayL, cornersL, (11,11), (-1,-1), 
                        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            cornersR2 = cv2.cornerSubPix(grayR, cornersR, (11,11), (-1,-1), 
                        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            
            imgpoints_L.append(cornersL2)
            imgpoints_R.append(cornersR2)
            valid_frames += 1
            print(f"Found corners in frame {frame_count}")

    zed.close()
    
    if valid_frames < 10:
        print("Error: Not enough valid frames found. Check lighting or board size.")
        return

    print(f"Calibrating with {valid_frames} pairs...")
    
    # 2. Calibrate Stereo Cameras
    # This calculates the new focal lengths, distortion, and relation between cameras
    img_size = (grayL.shape[1], grayL.shape[0])
    
    ret, M1, d1, M2, d2, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpoints_L, imgpoints_R, 
        None, None, None, None, img_size,
        flags=cv2.CALIB_FIX_INTRINSIC # Optional: remove this if you want full recalculation
    )

    print(f"Calibration RMS Error: {ret}")
    print("Saving to XML/YML...")

    # 3. Save file for ZED SDK
    cv_file = cv2.FileStorage(OUTPUT_FILE, cv2.FILE_STORAGE_WRITE)
    cv_file.write("M1", M1) # Left Intrinsics
    cv_file.write("D1", d1) # Left Distortion
    cv_file.write("M2", M2) # Right Intrinsics
    cv_file.write("D2", d2) # Right Distortion
    cv_file.write("R", R)   # Rotation between eyes
    cv_file.write("T", T)   # Translation between eyes
    cv_file.release()
    
    print(f"Done! Calibration saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()