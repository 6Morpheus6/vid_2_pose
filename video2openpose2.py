import gradio as gr
from controlnet_aux import OpenposeDetector, DWposeDetector
import os
import cv2
import numpy as np
from PIL import Image
from moviepy.editor import *
import argparse
import torch

def main(
    input_path,
    output_path="./outputs/",
    pose_model="dwpose",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if any(x in pose_model for x in ["openpose", "hand", "face", "full"]):
        openpose = OpenposeDetector.from_pretrained("lllyasviel/ControlNet").to(device)
    else:
        dwpose = DWposeDetector(
            det_config=os.path.join(os.path.dirname(__file__), "yolox_l_8xb8-300e_coco.py"),
            pose_config=os.path.join(os.path.dirname(__file__), "dwpose-l_384x288.py"),
            device=device,
        )

    def get_frames(video_in):
        clip = VideoFileClip(video_in)
        target_fps = 30 if clip.fps > 30 else clip.fps
        clip_resized = clip.resize(height=512)
        
        frames = []
        for frame in clip_resized.iter_frames(fps=target_fps, dtype='uint8'):
            frames.append(frame)
            
        return frames, target_fps

    def get_openpose_filter(image_array):
        image = Image.fromarray(image_array)
        
        if "full" in pose_model:
            image = openpose(image, include_hand=True, include_face=True)
        elif "hand" in pose_model:
            image = openpose(image, include_hand=True)
        elif "face" in pose_model:
            image = openpose(image, include_face=True)
        elif "openpose" in pose_model:
            image = openpose(image)
        else:
            image = dwpose(image)
            
        return np.array(image)

    def create_video(frames, fps, type_name):
        clip = ImageSequenceClip(frames, fps=fps)
        path = os.path.join(output_path, f"{type_name}_result.mp4")
        clip.write_videofile(path, fps=fps, logger=None)
        return path

    def convertG2V(imported_gif):
        clip = VideoFileClip(imported_gif.name)
        path = os.path.join(output_path, "my_gif_video.mp4")
        clip.write_videofile(path, logger=None)
        return path

    def infer(video_in):
        frames_list, fps = get_frames(video_in)
        result_frames = []

        for frame_array in frames_list:
            openpose_frame = get_openpose_filter(frame_array)
            result_frames.append(openpose_frame)

        final_vid = create_video(result_frames, fps, "pose")
        return final_vid, [final_vid]

    title = """
    <div style="text-align: center; max-width: 500px; margin: 0 auto;">
        <div style="display: inline-flex; align-items: center; gap: 0.8rem; font-size: 1.75rem; margin-bottom: 10px;">
            <h1 style="font-weight: 600; margin-bottom: 7px;">Video to Pose</h1>
        </div>
    </div>
    """

    with gr.Blocks() as demo:
        with gr.Column():
            gr.HTML(title)
            with gr.Row():
                with gr.Column():
                    video_input = gr.Video(source="upload", type="filepath")
                    gif_input = gr.File(label="import a GIF instead", file_types=[".gif"])
                    gif_input.change(fn=convertG2V, inputs=gif_input, outputs=video_input)
                    submit_btn = gr.Button("Submit")

                with gr.Column():
                    video_output = gr.Video()
                    file_output = gr.Files()

        submit_btn.click(
            fn=infer, inputs=[video_input], outputs=[video_output, file_output]
        )

    demo.launch()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_path", type=str)
    parser.add_argument("-o", "--output_path", type=str, default="./outputs/")
    parser.add_argument("--pose_model", type=str, default="dwpose")
    args = parser.parse_args()

    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)

    main(args.input_path, args.output_path, args.pose_model)
