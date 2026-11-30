import numpy as np      
import random 
import cv2


def reduce_quality(frame, scale_percent):
    h, w, _ = frame.shape
    
    small_w = int(w * scale_percent / 100)
    small_h = int(h * scale_percent / 100)
    small_frame = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
    
    return cv2.resize(small_frame, (w, h), interpolation=cv2.INTER_LINEAR)


def color_bleed(frame, blur_amount):

    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
    
    yuv[:, :, 1] = cv2.GaussianBlur(yuv[:, :, 1], (blur_amount, blur_amount), 0)
    yuv[:, :, 2] = cv2.GaussianBlur(yuv[:, :, 2], (blur_amount, blur_amount), 0)
    
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

def sync_error(frame, chance):

    h, _, _ = frame.shape
    output = frame.copy()

    for i in range(h):
        if np.random.rand() < chance:
            shift = np.random.randint(-50, 50)
            thickness = random.randint(4, 15) 
            output[i:i+thickness] = np.roll(output[i:i+thickness], shift, axis=1)
    return output

def interlacing_artifacts(frame, shift_amount):
        
    output = frame.copy()
    
    direction = random.choice([-1, 1])
    shift = direction * random.randint(2, shift_amount)
    
    output[0::2, :, :] = np.roll(output[0::2, :, :], shift, axis=1)
    return output

def analog_static(frame, intensity):
  
    h, w, _ = frame.shape    
    
    output = frame.copy().astype(np.float32)

    prob = intensity * 0.04


    num_glitches = int(h * intensity * 0.01)

    rnd = np.random.rand(h, w)
        
    
    output[rnd < prob] = 0      

    output[rnd > 1 - prob] = 255 

    for _ in range(num_glitches):

        y = random.randint(0, h - 30) 
                
        channel = random.randint(0, 2)

        thickness = random.randint(5, 20) 
        
  
        max_shift = int(w * 0.5)
        shift = random.randint(-max_shift, max_shift)

        output[y : y + thickness, :, channel] = np.roll(output[y : y + thickness, :, channel], shift, axis=1)

    return np.clip(output, 0, 255).astype(np.uint8)