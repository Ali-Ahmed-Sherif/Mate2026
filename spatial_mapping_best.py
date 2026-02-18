########################################################################
#
# Copyright (c) 2022, STEREOLABS.
#
# All rights reserved.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
########################################################################

import sys
import time
import pyzed.sl as sl
import ogl_viewer.viewer as gl
import argparse


def main(opt):
    init = sl.InitParameters()

    # Neural Plus: best depth quality on thin / low-texture surfaces (white PVC)
    init.depth_mode = sl.DEPTH_MODE.NEURAL_PLUS

    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP

    # 0.3 m min → cuts near-field lens noise
    # 3.52 m max → tight enough to exclude background walls / furniture
    init.depth_minimum_distance = 0.3
    init.depth_maximum_distance = 3.52

    parse_args(init, opt)

    zed = sl.Camera()
    status = zed.open(init)
    if status > sl.ERROR_CODE.SUCCESS:
        print("Camera Open : " + repr(status) + ". Exit program.")
        exit()

    camera_infos = zed.get_camera_information()
    pose = sl.Pose()

    # GEN_3: neural tracking pipeline — handles low-texture white pipes and
    # open-air gaps between segments far better than GEN_1 / GEN_2.
    # area_memory ON: loop-closure correction each time red markers re-appear.
    tracking_state = sl.POSITIONAL_TRACKING_STATE.OFF
    positional_tracking_parameters = sl.PositionalTrackingParameters()
    positional_tracking_parameters.mode = sl.POSITIONAL_TRACKING_MODE.GEN_3
    positional_tracking_parameters.enable_area_memory = True

    returned_state = zed.enable_positional_tracking(positional_tracking_parameters)
    if returned_state != sl.ERROR_CODE.SUCCESS:
        print("Enable Positional Tracking : " + repr(returned_state) + ". Exit program.")
        exit()

    # ── Always FUSED_POINT_CLOUD ─────────────────────────────────────────────
    # Mesh mode removed: the mesh fill algorithm collapses hollow frame geometry.
    # Point cloud preserves the raw pipe positions without phantom surfaces.
    spatial_mapping_parameters = sl.SpatialMappingParameters(
        resolution=sl.MAPPING_RESOLUTION.HIGH,    # 1 cm — captures thin pipe cylinders accurately
        mapping_range=sl.MAPPING_RANGE.MEDIUM,    # fallback enum; range_meter overrides below
        max_memory_usage=4200,                    # 4 GB — for Neural Plus + GEN_3 on 4050
        save_texture=False,
        use_chunk_only=True,
        reverse_vertex_order=False,
        map_type=sl.SPATIAL_MAP_TYPE.FUSED_POINT_CLOUD
    )
    # Set range directly in meters — avoids enum version differences across SDK releases
    # 3.5 m: tight enough to exclude background walls/furniture, matches max depth
    spatial_mapping_parameters.range_meter = 3.5

    # stability_counter 30: filters phantom fills in open spaces between pipes
    # without requiring excessively slow movement (original 50 was too conservative)
    spatial_mapping_parameters.stability_counter = 30

    pymesh = sl.FusedPointCloud()

    tracking_state = sl.POSITIONAL_TRACKING_STATE.OFF
    mapping_state = sl.SPATIAL_MAPPING_STATE.NOT_ENABLED

    runtime_parameters = sl.RuntimeParameters()
    runtime_parameters.confidence_threshold = 50

    mapping_activated = False

    image = sl.Mat()
    point_cloud = sl.Mat()
    pose = sl.Pose()

    viewer = gl.GLViewer()
    # Pass 0 (not build_mesh) — always point cloud mode
    viewer.init(camera_infos.camera_configuration.calibration_parameters.left_cam, pymesh, 0)

    last_call = time.time()

    while viewer.is_available():
        if zed.grab(runtime_parameters) <= sl.ERROR_CODE.SUCCESS:
            zed.retrieve_image(image, sl.VIEW.LEFT)
            tracking_state = zed.get_position(pose)

            if mapping_activated:
                mapping_state = zed.get_spatial_mapping_state()
                duration = time.time() - last_call

                if duration > .5 and viewer.chunks_updated():
                    zed.request_spatial_map_async()
                    last_call = time.time()

                if zed.get_spatial_map_request_status_async() == sl.ERROR_CODE.SUCCESS:
                    zed.retrieve_spatial_map_async(pymesh)
                    viewer.update_chunks()

            change_state = viewer.update_view(image, pose.pose_data(), tracking_state, mapping_state)

            if change_state:
                if not mapping_activated:
                    init_pose = sl.Transform()
                    zed.reset_positional_tracking(init_pose)

                    # Fine resolution and range overrides
                    spatial_mapping_parameters.resolution_meter = 0.05   # 1 cm
                    spatial_mapping_parameters.range_meter = 3.15          # 3.5 m, matches max depth
                    spatial_mapping_parameters.use_chunk_only = True
                    spatial_mapping_parameters.save_texture = False
                    spatial_mapping_parameters.map_type = sl.SPATIAL_MAP_TYPE.FUSED_POINT_CLOUD

                    zed.enable_spatial_mapping(spatial_mapping_parameters)

                    pymesh.clear()
                    viewer.clear_current_mesh()

                    last_call = time.time()
                    mapping_activated = True

                else:
                    # Extract full point cloud
                    zed.extract_whole_spatial_map(pymesh)

                    # No mesh filtering applied — NONE preserves thin pipe geometry.
                    # MEDIUM / HIGH would decimate and collapse narrow cylinders.

                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    filepath = f"pointcloud_{timestamp}.ply"
                    status = pymesh.save(filepath)
                    if status:
                        print(f"Point cloud saved: {filepath}")
                    else:
                        print(f"Failed to save point cloud: {filepath}")

                    mapping_state = sl.SPATIAL_MAPPING_STATE.NOT_ENABLED
                    mapping_activated = False

    # Cleanup
    image.free(memory_type=sl.MEM.GPU)
    pymesh.clear()
    zed.disable_spatial_mapping()
    zed.disable_positional_tracking()
    zed.close()


def parse_args(init, opt):
    if len(opt.input_svo_file) > 0 and opt.input_svo_file.endswith((".svo", ".svo2")):
        init.set_from_svo_file(opt.input_svo_file)
        print("[Sample] Using SVO File input: {0}".format(opt.input_svo_file))
    elif len(opt.ip_address) > 0:
        ip_str = opt.ip_address
        if ip_str.replace(':', '').replace('.', '').isdigit() and len(ip_str.split('.')) == 4 and len(ip_str.split(':')) == 2:
            init.set_from_stream(ip_str.split(':')[0], int(ip_str.split(':')[1]))
            print("[Sample] Using Stream input, IP : ", ip_str)
        elif ip_str.replace(':', '').replace('.', '').isdigit() and len(ip_str.split('.')) == 4:
            init.set_from_stream(ip_str)
            print("[Sample] Using Stream input, IP : ", ip_str)
        else:
            print("Invalid IP format. Using live stream")

    if "HD2K" in opt.resolution:
        init.camera_resolution = sl.RESOLUTION.HD2K
        print("[Sample] Using Camera in resolution HD2K")
    elif "HD1200" in opt.resolution:
        init.camera_resolution = sl.RESOLUTION.HD1200
        print("[Sample] Using Camera in resolution HD1200")
    elif "HD1080" in opt.resolution:
        init.camera_resolution = sl.RESOLUTION.HD1080
        print("[Sample] Using Camera in resolution HD1080")
    elif "HD720" in opt.resolution:
        init.camera_resolution = sl.RESOLUTION.HD720
        print("[Sample] Using Camera in resolution HD720")
    elif "SVGA" in opt.resolution:
        init.camera_resolution = sl.RESOLUTION.SVGA
        print("[Sample] Using Camera in resolution SVGA")
    elif "VGA" in opt.resolution:
        init.camera_resolution = sl.RESOLUTION.VGA
        print("[Sample] Using Camera in resolution VGA")
    elif len(opt.resolution) > 0:
        print("[Sample] No valid resolution entered. Using default")
    else:
        print("[Sample] Using default resolution")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_svo_file', type=str, help='Path to an .svo file, if you want to replay it', default='')
    parser.add_argument('--ip_address', type=str, help='IP Address, in format a.b.c.d:port or a.b.c.d, if you have a streaming setup', default='')
    parser.add_argument('--resolution', type=str, help='Resolution, can be either HD2K, HD1200, HD1080, HD720, SVGA or VGA', default='')
    opt = parser.parse_args()

    if len(opt.input_svo_file) > 0 and len(opt.ip_address) > 0:
        print("Specify only input_svo_file or ip_address, or none to use wired camera, not both. Exit program")
        exit()

    main(opt)