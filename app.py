import cv2
import easyocr
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

def process_video(input_video_path, output_video_path, new_text, font_path="arial.ttf"):
    print("Video process hona shuru...")
    
    # 1. Video load karein
    cap = cv2.VideoCapture(input_video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Output video save karne ke liye
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    # 2. OCR Reader (Text detect karne ke liye)
    reader = easyocr.Reader(['en'], gpu=False)
    
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        print(f"Frame {frame_count} process ho raha hai...")
        
        # 3. Text detect karein
        results = reader.readtext(frame)
        
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        
        # 4. Mask banayein (Text ki jagah)
        for (bbox, text, prob) in results:
            (top_left, top_right, bottom_right, bottom_left) = bbox
            top_left = tuple(map(int, top_left))
            bottom_right = tuple(map(int, bottom_right))
            
            # Box ke andar white mask banayein
            cv2.rectangle(mask, top_left, bottom_right, 255, -1)
            
            # Naya text add karein (PIL use karke)
            img_pil = Image.fromarray(frame)
            draw = ImageDraw.Draw(img_pil)
            try:
                font = ImageFont.truetype(font_path, 30) # Font size 30
            except:
                font = ImageFont.load_default()
            
            # Naya text likhein (position text ke upar)
            text_position = (top_left[0], top_left[1] - 10)
            draw.text(text_position, new_text, font=font, fill=(255, 255, 255))
            frame = np.array(img_pil)
            
        # 5. Text Remove karein (Inpainting)
        if np.any(mask):
            frame = cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)
            
            # Wapas naya text likhein (Kyunki inpaint text ko blur kar deta hai)
            for (bbox, text, prob) in results:
                (top_left, top_right, bottom_right, bottom_left) = bbox
                top_left = tuple(map(int, top_left))
                
                img_pil = Image.fromarray(frame)
                draw = ImageDraw.Draw(img_pil)
                try:
                    font = ImageFont.truetype(font_path, 30)
                except:
                    font = ImageFont.load_default()
                    
                text_position = (top_left[0], top_left[1] - 10)
                draw.text(text_position, new_text, font=font, fill=(0, 255, 0)) # Green color
                frame = np.array(img_pil)

        # 6. Frame save karein
        out.write(frame)
        
    cap.release()
    out.release()
    print("Video tayyar hai! Output: ", output_video_path)

if __name__ == "__main__":
    # Example usage (Aap yahan apni video ka naam dalenge)
    input_vid = "input.mp4"
    output_vid = "output.mp4"
    text_to_add = "Naya Text Yahan"
    
    if os.path.exists(input_vid):
        process_video(input_vid, output_vid, text_to_add)
    else:
        print("Input video nahi mili. Pehle 'input.mp4' upload karein.")
