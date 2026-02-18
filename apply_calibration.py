import pyzed.sl as sl

def main():
    zed = sl.Camera()
    
    # Initialize parameters
    init_params = sl.InitParameters()
    init_params.depth_mode = sl.DEPTH_MODE.ULTRA 
    init_params.coordinate_units = sl.UNIT.METER
    
    # --- THE IMPORTANT PART ---
    # Load the underwater file you just created
    init_params.optional_opencv_calibration_file = "underwater_calibration.yml"
    # --------------------------

    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print("Error opening camera")
        exit()
        
    print("Camera opened with Underwater Calibration!")
    # Proceed with your depth sensing...

if __name__ == "__main__":
    main()