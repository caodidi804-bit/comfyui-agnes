"""
AgnesAI Video Generator for ComfyUI
Input: 9 ref images (6 person + 3 scene) + prompt
Output: frames(IMAGE) + fps(INT) -> connect to official SaveVideo node
"""

import os, sys, time, json, base64, subprocess, tempfile
from typing import Optional, List, Tuple
from io import BytesIO

import numpy as np
import torch
import requests
from PIL import Image

try:
    import folder_paths
except ImportError:
    class folder_paths:
        @staticmethod
        def get_output_directory(): return os.path.join(os.getcwd(), "output")

AGNES_BASE_URL = "https://apihub.agnes-ai.com/v1"
AGNES_VIDEO_MODEL = "agnes-video-v2.0"
MAX_IMAGE_DIM = 512
JPEG_QUALITY = 85

FRAMES_OPTIONS = {
    "3s (~81 frames)": 81, "5s (~121 frames)": 121,
    "7s (~161 frames)": 161, "8s (~201 frames)": 201,
    "10s (~241 frames)": 241, "12s (~281 frames)": 281,
    "13s (~321 frames)": 321, "15s (~361 frames)": 361,
    "17s (~401 frames)": 401, "18s (~441 frames)": 441,
}

RESOLUTION_OPTIONS = {
    "720p Landscape (1152x768)": (1152, 768),
    "720p Portrait (768x1152)": (768, 1152),
    "720p Square (768x768)": (768, 768),
    "SD Landscape (1024x576)": (1024, 576),
    "SD Portrait (576x1024)": (576, 1024),
    "1080p Landscape (1920x1088)": (1920, 1088),
    "1080p Portrait (1088x1920)": (1088, 1920),
}

STYLE_MODIFIERS = {
    "cinematic": "Cinematic quality, 24fps film look, shallow depth of field, professional color grading, smooth fluid motion",
    "anime": "Anime style, vibrant colors, clean linework, dynamic composition, 2D animation aesthetic",
    "realistic": "Photorealistic, lifelike details, natural lighting, realistic physics and motion",
    "fantasy": "Fantasy aesthetic, magical atmosphere, ethereal lighting, epic scale, mythical ambiance",
    "cyberpunk": "Cyberpunk aesthetic, neon-noir lighting, high-tech low-life atmosphere, rain-slicked streets",
}


def tensor_to_pil(img_tensor, max_dim=MAX_IMAGE_DIM):
    if len(img_tensor.shape) == 4: arr = img_tensor[0].cpu().numpy()
    else: arr = img_tensor.cpu().numpy()
    arr = np.clip(arr, 0.0, 1.0); arr = (arr * 255.0).astype(np.uint8)
    mode = "RGB" if arr.shape[-1] == 3 else "RGBA"
    pil = Image.fromarray(arr, mode=mode)
    if mode == "RGBA":
        bg = Image.new("RGB", pil.size, (255, 255, 255))
        bg.paste(pil, mask=pil.split()[3]); pil = bg
    w, h = pil.size
    if max(w, h) > max_dim:
        r = max_dim / max(w, h)
        pil = pil.resize((int(w * r), int(h * r)), Image.LANCZOS)
    return pil


def build_reference_grid(person_images, scene_images, cell_size=256):
    header_h = 24
    gw, gh = cell_size * 3, cell_size * 3 + header_h
    grid = Image.new("RGB", (gw, gh), (30, 30, 30))
    for i in range(6):
        r, c = i // 3, i % 3
        if i < len(person_images):
            p = tensor_to_pil(person_images[i], max_dim=cell_size)
            grid.paste(p.resize((cell_size, cell_size), Image.LANCZOS),
                       (c * cell_size, r * cell_size + header_h))
    for i in range(3):
        if i < len(scene_images):
            p = tensor_to_pil(scene_images[i], max_dim=cell_size)
            grid.paste(p.resize((cell_size, cell_size), Image.LANCZOS),
                       (i * cell_size, 2 * cell_size + header_h))
    return grid


def grid_to_data_uri(grid):
    buf = BytesIO()
    grid.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def get_video_resolution(video_path):
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", video_path],
            capture_output=True, timeout=15)
        if result.returncode == 0:
            w, h = result.stdout.decode().strip().split("x")
            return int(w), int(h)
    except Exception: pass
    return None


def extract_all_frames(video_path):
    dims = get_video_resolution(video_path)
    if dims is None: return None
    width, height = dims
    print(f"[AgnesAI] Video resolution: {width}x{height}")
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, timeout=180)
        if result.returncode != 0 or len(result.stdout) == 0: return None
        raw = result.stdout
        frame_bytes = width * height * 3
        num_frames = len(raw) // frame_bytes
        if num_frames == 0: return None
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(num_frames, height, width, 3)
        tensor = torch.from_numpy(arr.astype(np.float32)) / 255.0
        print(f"[AgnesAI] Extracted {num_frames} frames")
        return tensor
    except Exception as e:
        print(f"[AgnesAI] Frame extraction failed: {e}")
        return None


def create_video_task(prompt, api_key, image_data_uri=None, num_frames=121,
                      width=1152, height=768, frame_rate=24.0,
                      negative_prompt="", seed=None):
    body = {"model": AGNES_VIDEO_MODEL, "prompt": prompt,
            "num_frames": num_frames, "width": width, "height": height,
            "frame_rate": frame_rate}
    if image_data_uri: body["image"] = image_data_uri
    if negative_prompt: body["negative_prompt"] = negative_prompt
    if seed is not None and seed >= 0: body["seed"] = seed
    try:
        resp = requests.post(f"{AGNES_BASE_URL}/videos", json=body,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}, timeout=30)
        if resp.status_code in (200, 201):
            d = resp.json(); vid = d.get("video_id", "")
            if vid: return vid
        print(f"[AgnesAI] API error ({resp.status_code}): {resp.text[:300]}")
        return None
    except requests.RequestException as e:
        print(f"[AgnesAI] Connection error: {e}"); return None


def poll_video(video_id, api_key, interval=10.0, max_wait=1200.0):
    start = time.time(); attempt = 0
    while time.time() - start < max_wait:
        attempt += 1; elapsed = time.time() - start
        try:
            resp = requests.get("https://apihub.agnes-ai.com/agnesapi",
                params={"video_id": video_id},
                headers={"Authorization": f"Bearer {api_key}"}, timeout=30)
            d = resp.json(); s = d.get("status", "unknown")
            if s == "completed":
                url = d.get("url") or d.get("remixed_from_video_id")
                if url: return url
                return None
            elif s == "failed": return None
            else:
                prog = d.get("progress", "?"); p = f"({prog}%)" if prog != "?" else ""
                sys.stdout.write(f"\r[AgnesAI] [{attempt}] {s} {p} -- {elapsed:.0f}s  ")
                sys.stdout.flush()
        except requests.RequestException: pass
        time.sleep(interval)
    return None


def download_video(video_url, output_path):
    try:
        resp = requests.get(video_url, timeout=120, stream=True); resp.raise_for_status()
        with open(output_path, "wb") as f:
            for chunk in resp.iter_content(8192):
                if chunk: f.write(chunk)
        mb = os.path.getsize(output_path) / (1024*1024)
        print(f"[AgnesAI] Downloaded: {mb:.1f} MB"); return True
    except requests.RequestException: return False


def build_prompt(user_prompt, num_person, num_scene, style):
    parts = [
        f"Reference is a 3x3 grid: top 2 rows = {num_person} character refs, bottom row = {num_scene} scene refs."
    ]
    parts.append(user_prompt)
    parts.append(STYLE_MODIFIERS.get(style, STYLE_MODIFIERS["cinematic"]))
    parts.append("Smooth cinematic motion, no cuts, natural fluid movement")
    return ". ".join(parts) + "."


class AgnesAIVideoGenerator:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "Characters walking through scenes, natural motion, cinematic lighting, smooth camera", "placeholder": "Describe the video (English recommended)..."}),
                "api_key": ("STRING", {"multiline": False, "default": "", "placeholder": "sk-your-agnes-api-key"}),
                "duration": (list(FRAMES_OPTIONS.keys()), {"default": "5s (~121 frames)"}),
                "resolution": (list(RESOLUTION_OPTIONS.keys()), {"default": "720p Landscape (1152x768)"}),
                "fps_value": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 60.0, "step": 1.0, "display": "number"}),
                "visual_style": (["cinematic","anime","realistic","fantasy","cyberpunk"], {"default":"cinematic"}),
                "seed": ("INT", {"default":-1, "min":-1, "max":2147483647, "step":1, "display":"number"}),
            },
            "optional": {
                "person_ref_1": ("IMAGE",), "person_ref_2": ("IMAGE",),
                "person_ref_3": ("IMAGE",), "person_ref_4": ("IMAGE",),
                "person_ref_5": ("IMAGE",), "person_ref_6": ("IMAGE",),
                "scene_ref_1": ("IMAGE",), "scene_ref_2": ("IMAGE",),
                "scene_ref_3": ("IMAGE",),
                "negative_prompt": ("STRING", {"multiline":True, "default":"", "placeholder":"What to avoid (optional)"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("frames", "fps")
    FUNCTION = "generate"
    CATEGORY = "AgnesAI/Video"
    DESCRIPTION = "AI video from up to 9 refs. Connect frames->SaveVideo, fps->SaveVideo."

    def generate(self, prompt, api_key, duration, resolution, fps_value, visual_style, seed,
                 person_ref_1=None, person_ref_2=None, person_ref_3=None,
                 person_ref_4=None, person_ref_5=None, person_ref_6=None,
                 scene_ref_1=None, scene_ref_2=None, scene_ref_3=None,
                 negative_prompt=""):
        blank = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        fps_int = int(fps_value)

        if not api_key or not api_key.strip().startswith("sk-"):
            print("[AgnesAI] ERROR: Invalid API key"); return (blank, fps_int)
        api_key = api_key.strip()

        person_refs = [p for p in [person_ref_1,person_ref_2,person_ref_3,
                                    person_ref_4,person_ref_5,person_ref_6] if p is not None]
        scene_refs = [s for s in [scene_ref_1,scene_ref_2,scene_ref_3] if s is not None]

        print(f"\n[AgnesAI] Full Ref: {len(person_refs)}p + {len(scene_refs)}s | {duration} | {visual_style}")

        image_uri = None
        if person_refs or scene_refs:
            grid = build_reference_grid(person_refs, scene_refs)
            image_uri = grid_to_data_uri(grid)
            print(f"[AgnesAI] Grid: {grid.size[0]}x{grid.size[1]} -> {len(image_uri)//1024}KB")

        full_prompt = build_prompt(prompt, len(person_refs), len(scene_refs), visual_style)
        num_frames = FRAMES_OPTIONS[duration]
        width, height = RESOLUTION_OPTIONS[resolution]
        actual_seed = seed if seed >= 0 else None

        video_id = create_video_task(prompt=full_prompt, api_key=api_key,
            image_data_uri=image_uri, num_frames=num_frames, width=width,
            height=height, frame_rate=fps_value, negative_prompt=negative_prompt, seed=actual_seed)
        if not video_id: return (blank, fps_int)

        print("[AgnesAI] Polling (2-10 min)...")
        video_url = poll_video(video_id, api_key)
        if not video_url: return (blank, fps_int)

        try: output_dir = folder_paths.get_output_directory()
        except: output_dir = os.path.join(os.getcwd(), "output")
        os.makedirs(output_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"agnes_{ts}.mp4")

        if not download_video(video_url, output_path): return (blank, fps_int)

        frames_tensor = extract_all_frames(output_path)
        if frames_tensor is None:
            print("[AgnesAI] WARNING: Frame extraction failed, using placeholder")
            if person_refs or scene_refs:
                g = build_reference_grid(person_refs, scene_refs, cell_size=128)
                arr = np.array(g.convert("RGB")).astype(np.float32) / 255.0
                frames_tensor = torch.from_numpy(arr).unsqueeze(0)
            else:
                frames_tensor = blank

        sz = frames_tensor.shape
        print(f"[AgnesAI] COMPLETE: {sz[0]} frames {sz[2]}x{sz[1]} @ {fps_int}fps")
        return (frames_tensor, fps_int)


class AgnesAIText2Video:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline":True, "default":"A serene mountain lake at sunrise, gentle ripples, mist rising, cinematic wide shot", "placeholder":"Describe the video..."}),
                "api_key": ("STRING", {"multiline":False, "default":"", "placeholder":"sk-your-agnes-api-key"}),
                "duration": (list(FRAMES_OPTIONS.keys()), {"default":"5s (~121 frames)"}),
                "resolution": (list(RESOLUTION_OPTIONS.keys()), {"default":"720p Landscape (1152x768)"}),
                "fps_value": ("FLOAT", {"default":24.0, "min":1.0, "max":60.0, "step":1.0, "display":"number"}),
                "seed": ("INT", {"default":-1, "min":-1, "max":2147483647, "step":1, "display":"number"}),
            },
            "optional": {
                "negative_prompt": ("STRING", {"multiline":True, "default":"", "placeholder":"Avoid: blur, distortion, watermarks"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("frames", "fps")
    FUNCTION = "generate"
    CATEGORY = "AgnesAI/Video"
    DESCRIPTION = "Text-to-video. Connect frames->SaveVideo, fps->SaveVideo."

    def generate(self, prompt, api_key, duration, resolution, fps_value, seed, negative_prompt=""):
        blank = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        fps_int = int(fps_value)

        if not api_key or not api_key.strip().startswith("sk-"):
            return (blank, fps_int)
        api_key = api_key.strip()

        num_frames = FRAMES_OPTIONS[duration]
        width, height = RESOLUTION_OPTIONS[resolution]
        actual_seed = seed if seed >= 0 else None

        print(f"\n[AgnesAI] Text-to-Video: {prompt[:80]}...")
        video_id = create_video_task(prompt=prompt, api_key=api_key,
            num_frames=num_frames, width=width, height=height,
            frame_rate=fps_value, negative_prompt=negative_prompt, seed=actual_seed)
        if not video_id: return (blank, fps_int)

        video_url = poll_video(video_id, api_key)
        if not video_url: return (blank, fps_int)

        try: output_dir = folder_paths.get_output_directory()
        except: output_dir = os.path.join(os.getcwd(), "output")
        os.makedirs(output_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"agnes_{ts}.mp4")
        if not download_video(video_url, output_path): return (blank, fps_int)

        frames_tensor = extract_all_frames(output_path)
        if frames_tensor is None: frames_tensor = blank

        print(f"[AgnesAI] COMPLETE: {frames_tensor.shape[0]} frames @ {fps_int}fps")
        return (frames_tensor, fps_int)


NODE_CLASS_MAPPINGS = {
    "AgnesAI_VideoGen_FullRef": AgnesAIVideoGenerator,
    "AgnesAI_VideoGen_Text2Vid": AgnesAIText2Video,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AgnesAI_VideoGen_FullRef": "AgnesAI Full Reference Video (9 Images)",
    "AgnesAI_VideoGen_Text2Vid": "AgnesAI Text-to-Video",
}
